"""
QCoDeS driver for the QuantumKelvin QK-PVS-100
Multi-Channel Precision Voltage Source.

The instrument speaks an ASCII protocol over USB-serial at a fixed baud
rate of 28800. The firmware requires > 10 ms between successive writes
(intervals shorter than 10 ms can raise ERR:03).

Serial protocol
---------------
    DEVID?           identification string, e.g. "QK-PVS-100-004"
    ErrMSG?          last error message (case-sensitive keyword!)
    S<ch>:<volt>     set channel <ch> immediately,        e.g. "S1:0.100000"
    ?<ch>            query channel <ch>; reply e.g. "+.100000"
    R<ch>:<volt>:<steps>   ramp channel <ch> to <volt> over <steps>
    Z<ch>:<steps>          ramp channel <ch> down to 0 V over <steps>
    P<ch>:<message>        show message (<= 8 chars) on channel display
    T<ch>:INTL|EXTR|EXTF|EXTH|EXTL    set trigger mode
    T<ch>:<Vlow>:<rise>:<Vhigh>:<plateau>:<fall>:<step_ms>   configure pulse
    T<ch>:TRIG       fire trigger (internal mode)
    T<ch>:STOP       disable trigger mode

Naming follows the lab convention: instrument class ``QuantumKelvinPVS100``,
channel class ``QKPVS100Channel``.

Example
-------
    >>> qk = QuantumKelvinPVS100("qk", port="COM4", num_channels=6)
    >>> qk.ch1.voltage(0.1)
    >>> qk.ch1.voltage()
    0.1
    >>> qk.ch1.ramp_to(0.5, steps=200)
    >>> qk.ch1.zero()
    >>> qk.close()
"""

from __future__ import annotations

import threading
import time
from typing import Any

import serial

from qcodes.instrument import ChannelList, Instrument, InstrumentChannel
from qcodes.parameters import Parameter
from qcodes.validators import Ints, Numbers, Strings

# Hardware/firmware constants
_PULSE_PAYLOAD_MAX_CHARS = 34   # manual: pulse command payload limit
_DISPLAY_MAX_CHARS = 8          # manual: display supports up to 8 chars
_STEP_TIME_MAX_MS = 10_000
_TRIGGER_MODES = frozenset({"INTL", "EXTR", "EXTF", "EXTH", "EXTL"})


class QKPVS100Channel(InstrumentChannel):
    """A single output channel of the QuantumKelvin QK-PVS-100."""

    def __init__(
        self,
        parent: "QuantumKelvinPVS100",
        name: str,
        channel: int,
        v_range: tuple[float, float] = (-10.0, 10.0),
    ) -> None:
        super().__init__(parent, name)

        if channel < 1:
            raise ValueError("channel must be a positive integer")
        self._channel = channel

        self.voltage: Parameter = self.add_parameter(
            name="voltage",
            label=f"Channel {channel} voltage",
            unit="V",
            get_cmd=self._get_voltage,
            set_cmd=self._set_voltage,
            vals=Numbers(v_range[0], v_range[1]),
            docstring=(
                f"DC output of channel {channel}. Setting writes "
                "'S<ch>:<v>' (immediate); reading issues '?<ch>'. For "
                "software ramping set `voltage.step` / `voltage.inter_delay`, "
                "or use the firmware `ramp_to` / `zero` methods."
            ),
        )

        self.ramp_steps: Parameter = self.add_parameter(
            name="ramp_steps",
            label=f"Channel {channel} default ramp steps",
            get_cmd=None,
            set_cmd=None,
            initial_value=100,
            vals=Ints(min_value=1),
            docstring="Default number of steps used by `ramp_to` and `zero`.",
        )

    # -- voltage I/O ---------------------------------------------------
    def _set_voltage(self, value: float) -> None:
        # Six decimals match the firmware readback format and avoid silent
        # rounding for sub-mV setpoints.
        self.parent.write(f"S{self._channel}:{value:.6f}")

    def _get_voltage(self) -> float:
        reply = self.parent.ask(f"?{self._channel}")
        try:
            return float(reply)
        except ValueError as err:
            raise ValueError(
                f"Unexpected reply on channel {self._channel}: {reply!r}"
            ) from err

    # -- firmware ramps ------------------------------------------------
    def ramp_to(
        self, voltage: float, steps: int | None = None, wait_time: float = 0.0
    ) -> None:
        """Ramp this channel to ``voltage`` via ``R<ch>:<volt>:<steps>``.

        ``wait_time`` (s) optionally blocks so a subsequent readback reflects
        the new value; the firmware ramp itself is non-blocking otherwise.
        """
        if steps is None:
            steps = int(self.ramp_steps())
        if steps <= 0:
            raise ValueError("steps must be a positive integer")

        self.parent.write(f"R{self._channel}:{voltage:.6f}:{steps:d}")
        self.voltage.cache.set(voltage)
        if wait_time > 0:
            time.sleep(wait_time)

    def zero(self, steps: int | None = None, wait_time: float = 0.0) -> None:
        """Ramp this channel to 0 V via ``Z<ch>:<steps>``."""
        if steps is None:
            steps = int(self.ramp_steps())
        if steps <= 0:
            raise ValueError("steps must be a positive integer")

        self.parent.write(f"Z{self._channel}:{steps:d}")
        self.voltage.cache.set(0.0)
        if wait_time > 0:
            time.sleep(wait_time)

    # -- display -------------------------------------------------------
    def display(self, message: str) -> None:
        """Show ``message`` (<= 8 chars, incl. spaces) on the channel display.

        Sent verbatim, so the message case is preserved.
        """
        if len(message) > _DISPLAY_MAX_CHARS:
            raise ValueError(
                f"message must be at most {_DISPLAY_MAX_CHARS} characters "
                "including spaces"
            )
        self.parent.write(f"P{self._channel}:{message}")

    # -- triggering ----------------------------------------------------
    def set_trigger_mode(self, mode: str) -> None:
        """Set trigger mode: INTL, EXTR, EXTF, EXTH or EXTL."""
        mode = mode.upper()
        if mode not in _TRIGGER_MODES:
            raise ValueError(f"mode must be one of {sorted(_TRIGGER_MODES)}")
        self.parent.write(f"T{self._channel}:{mode}")

    def configure_triggered_pulse(
        self,
        low_voltage: float,
        rising_steps: int,
        high_voltage: float,
        plateau_steps: int,
        falling_steps: int,
        step_time_ms: int,
    ) -> None:
        """Configure a triggered pulse.

        Command::

            T<ch>:Vlow:rise:Vhigh:plateau:fall:step_ms

        Example: ``T1:0:500:0.7:100:200:1``.
        """
        for label, value in {
            "rising_steps": rising_steps,
            "plateau_steps": plateau_steps,
            "falling_steps": falling_steps,
            "step_time_ms": step_time_ms,
        }.items():
            if int(value) <= 0:
                raise ValueError(f"{label} must be a positive integer")
        if step_time_ms > _STEP_TIME_MAX_MS:
            raise ValueError(f"step_time_ms must be <= {_STEP_TIME_MAX_MS} ms")

        cmd = (
            f"T{self._channel}:"
            f"{low_voltage:g}:{int(rising_steps)}:{high_voltage:g}:"
            f"{int(plateau_steps)}:{int(falling_steps)}:{int(step_time_ms)}"
        )
        payload = cmd.split(":", 1)[1]
        if len(payload) > _PULSE_PAYLOAD_MAX_CHARS:
            raise ValueError(
                f"Pulse payload too long ({len(payload)} chars); manual limit "
                f"is {_PULSE_PAYLOAD_MAX_CHARS}."
            )
        self.parent.write(cmd)

    def trigger(self) -> None:
        """Fire the trigger in internal trigger mode (``T<ch>:TRIG``)."""
        self.parent.write(f"T{self._channel}:TRIG")

    def stop_trigger_mode(self) -> None:
        """Disable trigger mode (``T<ch>:STOP``)."""
        self.parent.write(f"T{self._channel}:STOP")


class QuantumKelvinPVS100(Instrument):
    """QCoDeS driver for the QuantumKelvin QK-PVS-100 voltage source.

    Parameters
    ----------
    name
        QCoDeS instrument name.
    port
        Serial port (``"COM4"`` on Windows, ``"/dev/ttyUSB0"`` on Linux/Mac).
    num_channels
        Number of physical output channels on the unit.
    v_range
        Software voltage limits applied to every channel. The default
        ``(-10, 10)`` V is a safe placeholder; tighten for your DUT/range.
    baudrate
        Serial baud rate. Must be 28800 for QuantumKelvin firmware.
    timeout
        ``pyserial`` read/write timeout in seconds.
    command_interval
        Minimum delay between successive serial writes. Firmware spec is
        > 10 ms; 20 ms (the manufacturer example value) is the default.
    write_termination
        Appended to every command. Defaults to ``"\\n"``. NOTE: the two
        source drivers disagreed here (one used ``""``). Confirm against the
        hardware; pass ``write_termination=""`` if newline breaks comms.
    read_termination
        Terminator for read_until on replies. Defaults to ``"\\n"``.
    """

    def __init__(
        self,
        name: str,
        port: str,
        num_channels: int = 6,
        v_range: tuple[float, float] = (-10.0, 10.0),
        baudrate: int = 28800,
        timeout: float = 1.0,
        command_interval: float = 0.02,
        write_termination: str = "\n",
        read_termination: str = "\n",
        **kwargs: Any,
    ) -> None:
        super().__init__(name, **kwargs)

        self._command_interval = command_interval
        self._write_termination = write_termination
        self._read_termination = read_termination.encode("ascii")
        self._last_command_time = 0.0
        self._lock = threading.Lock()

        self._serial = serial.Serial(
            port=port,
            baudrate=baudrate,
            timeout=timeout,
            write_timeout=timeout,
        )
        # USB-serial bridge needs ~1 s after open before the first command.
        time.sleep(1.0)

        self.device_id: Parameter = self.add_parameter(
            name="device_id",
            label="Device ID",
            get_cmd=lambda: self.ask("DEVID?"),
            vals=Strings(),
        )
        self.error_message: Parameter = self.add_parameter(
            name="error_message",
            label="Last error message",
            # Verbatim 'ErrMSG?' keyword (case-sensitive on the firmware).
            get_cmd=lambda: self.ask("ErrMSG?"),
            vals=Strings(),
        )

        channels = ChannelList(self, "channels", QKPVS100Channel)
        for ch in range(1, num_channels + 1):
            channel = QKPVS100Channel(self, f"ch{ch}", ch, v_range=v_range)
            self.add_submodule(f"ch{ch}", channel)
            channels.append(channel)
        channels.lock()
        self.add_submodule("channels", channels)

        self.connect_message()

    # -- command pacing ------------------------------------------------
    def _wait_for_command_interval(self) -> None:
        remaining = self._command_interval - (
            time.monotonic() - self._last_command_time
        )
        if remaining > 0:
            time.sleep(remaining)

    # -- low-level I/O (qcodes calls these via .write / .ask) ----------
    def write_raw(self, cmd: str) -> None:
        with self._lock:
            self._wait_for_command_interval()
            self._serial.reset_input_buffer()
            self._serial.write((cmd + self._write_termination).encode("ascii"))
            self._serial.flush()
            self._last_command_time = time.monotonic()

    def ask_raw(self, cmd: str) -> str:
        with self._lock:
            self._wait_for_command_interval()
            self._serial.reset_input_buffer()
            self._serial.write((cmd + self._write_termination).encode("ascii"))
            self._serial.flush()
            self._last_command_time = time.monotonic()
            if self._read_termination:
                reply = self._serial.read_until(self._read_termination)
            else:
                reply = self._serial.readline()
        return reply.decode("ascii", errors="replace").strip()

    # -- qcodes hooks --------------------------------------------------
    def get_idn(self) -> dict[str, str | None]:
        try:
            reply = self.ask("DEVID?")
        except Exception:
            return {
                "vendor": "QuantumKelvin",
                "model": None,
                "serial": None,
                "firmware": None,
            }
        # "QK-PVS-100-004" -> model "QK-PVS-100", serial "004"
        parts = reply.split("-")
        if len(parts) >= 4:
            model: str | None = "-".join(parts[:3])
            serial_no: str | None = "-".join(parts[3:])
        else:
            model = reply or None
            serial_no = None
        return {
            "vendor": "QuantumKelvin",
            "model": model,
            "serial": serial_no,
            "firmware": None,
        }

    # -- multi-channel convenience -------------------------------------
    def ramp_all_to_zero(
        self, steps: int = 100, wait_time: float = 0.0
    ) -> None:
        """Fire ``Z<ch>:<steps>`` on every channel so they ramp in parallel.

        Much faster than calling ``zero`` per channel sequentially.
        """
        for sub in self.submodules.values():
            if isinstance(sub, QKPVS100Channel):
                self.write(f"Z{sub._channel}:{steps:d}")
                sub.voltage.cache.set(0.0)
        if wait_time > 0:
            time.sleep(wait_time)

    def close(self) -> None:
        try:
            ser = getattr(self, "_serial", None)
            if ser is not None and ser.is_open:
                ser.close()
        finally:
            super().close()
