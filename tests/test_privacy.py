from pathlib import Path

from spamdetect.data.privacy import anonymise, anonymise_file


def test_replaces_phone_numbers() -> None:
    text = "Call +92 300 1234567 or 0321-7654321 now"
    result = anonymise(text)
    assert result == "Call <PHONE> or <PHONE> now"


def test_replaces_links() -> None:
    text = "Claim prize at https://example.com/win or www.promo.pk/free"
    result = anonymise(text)
    assert result == "Claim prize at <URL> or <URL>"


def test_replaces_emails() -> None:
    text = "Reply to support@bank-alert.com for details"
    result = anonymise(text)
    assert result == "Reply to <EMAIL> for details"


def test_replaces_long_ids() -> None:
    text = "CNIC 35202-1234567-1 and account 123456789012"
    result = anonymise(text)
    assert result == "CNIC <ID> and account <ID>"


def test_clean_text_unchanged() -> None:
    text = "Your OTP is 482910 valid for 5 minutes"
    assert anonymise(text) == text


def test_empty_text() -> None:
    assert anonymise("") == ""


def test_mixed_language() -> None:
    text = "Bhai 03001234567 par call karo ya bit.ly/scam123 kholo"
    result = anonymise(text)
    assert result == "Bhai <PHONE> par call karo ya <URL> kholo"


def test_international_phone_formats_and_existing_placeholders() -> None:
    text = "Dial +92-300-1234567 or 0092 321 7654321; call 021-12345678 <PHONE>"
    assert anonymise(text) == "Dial <PHONE> or <PHONE>; call <PHONE> <PHONE>"


def test_preserves_short_codes_and_replaces_iban() -> None:
    text = "Send code 8300 to PK36SCBL0000001123456702"
    assert anonymise(text) == "Send code 8300 to <ID>"


def test_anonymise_file(tmp_path: Path) -> None:
    in_file = tmp_path / "raw.csv"
    out_file = tmp_path / "clean.csv"
    in_file.write_text(
        "text,label,kind,language\n"
        "Call 03001234567 now,spam,local,en\n"
        "See you at 5pm,ham,local,en\n",
        encoding="utf-8",
    )
    anonymise_file(in_file, out_file)
    content = out_file.read_text(encoding="utf-8")
    assert "<PHONE>" in content
    assert "03001234567" not in content
    assert "See you at 5pm" in content
