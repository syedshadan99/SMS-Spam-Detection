from spamdetect.text.simple_cleaner import clean_simple
from spamdetect.text.sms_cleaner import clean_sms


def test_simple_cleaner_basic() -> None:
    tokens = clean_simple("Win Rs.5000 NOW!! Call 12345.")
    assert tokens == ["win", "rs", "now", "call"]


def test_simple_cleaner_empty_and_roman_urdu() -> None:
    assert clean_simple("") == []
    assert clean_simple("   ") == []
    assert clean_simple("Bhai kal milte hain 5pm") == ["bhai", "kal", "milte", "hain", "pm"]


def test_sms_cleaner_links_phones_emails() -> None:
    text = "Visit https://promo.pk/win or call 03001234567 or email a@b.com"
    tokens = clean_sms(text)
    assert "<URL>" in tokens
    assert "<PHONE>" in tokens
    assert "<EMAIL>" in tokens


def test_sms_cleaner_otp_and_currency() -> None:
    text = "Your OTP is 482910 for Rs.500 and $20 or £10."
    tokens = clean_sms(text)
    assert "otp" in tokens
    assert "<NUM>" in tokens
    assert "rs" in tokens
    assert "$" in tokens
    assert "£" in tokens


def test_sms_cleaner_punctuation_empty_and_roman_urdu() -> None:
    assert clean_sms("") == []
    assert clean_sms("...!!!") == []
    tokens = clean_sms("Aap ka inaam nikla hai! Jaldi claim karein.")
    assert tokens == ["aap", "ka", "inaam", "nikla", "hai", "jaldi", "claim", "karein"]


def test_sms_cleaner_deterministic_for_training_and_demo() -> None:
    sample = "URGENT: Your OTP 991122 for £50 at www.bank.pk"
    assert clean_sms(sample) == clean_sms(sample)


def test_sms_cleaner_preserves_mixed_words_apostrophes_and_currency() -> None:
    tokens = clean_sms("4u don't pay ₨500 or rs 90. Email <EMAIL>")
    assert "4u" in tokens
    assert "don't" in tokens
    assert "₨" in tokens
    assert tokens.count("<NUM>") >= 2
    assert "<EMAIL>" in tokens


def test_simple_cleaner_supports_unicode_letters() -> None:
    assert clean_simple("خوش آمدید, Bhai!") == ["خوش", "آمدید", "bhai"]
