"""`eda_vendor` support: Xilinx boards default, Altera boards are declared and checked.

The DE25Nano draft profile must stay fail-closed until the official resource package and
bench measurements supply the fabric UART pins; these tests pin that behaviour so a later
edit cannot turn a guess into an accepted board fact.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parents[1]  # .../board-host-io
SKILLS = HERE.parent                        # .../skills
PROFILES = SKILLS / "board-profiles"


def load_board_facts():
    path = HERE / "scripts" / "board_facts.py"
    spec = importlib.util.spec_from_file_location("board_facts", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["board_facts"] = module
    spec.loader.exec_module(module)
    return module


def profile(relative: str) -> dict:
    return yaml.safe_load((PROFILES / relative).read_text(encoding="utf-8-sig"))


def xilinx_profile() -> tuple[dict, Path]:
    path = PROFILES / "AX7A200B" / "board_profile.yaml"
    return profile("AX7A200B/board_profile.yaml"), path


def completed_de25nano() -> dict:
    """The DE25Nano draft with the still-missing bench facts filled in *as a test fixture*.

    This is deliberately not a claim about the real board: it lets the vendor-field tests
    run against the real profile shape while every hardware-dependent value is still TBD.
    """
    data = copy.deepcopy(profile("DE25Nano/board_profile.yaml"))
    data["peripherals"]["uart"].update(
        {
            "fpga_rxd": "TEST_RX_PIN",
            "fpga_txd": "TEST_TX_PIN",
            "iostandard": "1.2-V",
            "provenance": "synthetic test fixture only; never a board fact",
        }
    )
    data["peripherals"]["uart"]["host_bridge"].update(
        {
            "usb_vid": "0403",
            "usb_pid": "6014",
            "provenance": "synthetic test fixture only; never a board fact",
        }
    )
    return data


def test_xilinx_profiles_default_to_xilinx_vendor():
    board_facts = load_board_facts()
    for relative in ("AX7A200B/board_profile.yaml", "NexysVideo/board_profile.yaml"):
        data = profile(relative)
        assert "eda_vendor" not in data, f"{relative} must not need a vendor marker to stay Xilinx"
        facts = board_facts.load_facts(data, PROFILES / relative)
        assert facts.eda_vendor == "xilinx"


def test_altera_vendor_is_declared_and_recorded():
    board_facts = load_board_facts()
    data, path = xilinx_profile()
    data["board_id"] = "SYNTH_ALTERA"
    data["eda_vendor"] = "altera"
    facts = board_facts.load_facts(data, path)
    assert facts.eda_vendor == "altera"
    assert facts.to_record()["eda_vendor"] == "altera"
    # The Xilinx facts are preserved; only the vendor family was overridden.
    assert facts.part == "xc7a200tfbg484-2"


def test_unknown_eda_vendor_is_refused():
    board_facts = load_board_facts()
    data, path = xilinx_profile()
    data["eda_vendor"] = "intel"
    with pytest.raises(board_facts.BoardFactError, match="known vendors"):
        board_facts.load_facts(data, path)


def test_tbd_eda_vendor_is_refused():
    board_facts = load_board_facts()
    data, path = xilinx_profile()
    data["eda_vendor"] = "TBD_VERIFY_VENDOR"
    with pytest.raises(board_facts.BoardFactError, match="TBD marker"):
        board_facts.load_facts(data, path)


def test_de25nano_tbd_uart_is_still_fail_closed():
    board_facts = load_board_facts()
    path = PROFILES / "DE25Nano" / "board_profile.yaml"
    data = copy.deepcopy(profile("DE25Nano/board_profile.yaml"))
    data["peripherals"]["uart"]["fpga_rxd"] = "TBD_FPGA_UART_RX_PIN"
    assert data["eda_vendor"] == "altera"
    with pytest.raises(board_facts.BoardFactError, match="peripherals.uart"):
        board_facts.load_facts(data, path)


def test_de25nano_official_revb_profile_loads_as_altera():
    board_facts = load_board_facts()
    path = PROFILES / "DE25Nano" / "board_profile.yaml"
    data = profile("DE25Nano/board_profile.yaml")
    facts = board_facts.load_facts(data, path)
    assert facts.eda_vendor == "altera"
    assert facts.part == "A5EB013BB23BE4SCS"
    assert facts.clock_kind == "single_ended"
    assert facts.clock_pins == ("V16",)
    assert facts.reset_pin == "C8"
    assert facts.uart_rx_pin == "BR19"
    assert facts.uart_tx_pin == "CJ1"
    assert facts.uart_usb_vid == 0x09FB
    assert facts.uart_usb_pid == 0x6026
    assert facts.core_frequency_mhz == 100.0
    assert facts.to_record()["eda_vendor"] == "altera"


def test_altera_vendor_does_not_weaken_provenance_requirements():
    board_facts = load_board_facts()
    data = completed_de25nano()
    data["peripherals"]["uart"]["provenance"] = ""
    with pytest.raises(board_facts.BoardFactError, match="provenance"):
        board_facts.load_facts(data, PROFILES / "DE25Nano/board_profile.yaml")
