def test_others_notification_goes_to_sender_email_for_manual_review(monkeypatch):
    import email_utils

    monkeypatch.setattr(
        email_utils.st,
        "secrets",
        {"general": {"sender_email": "sender@example.com"}},
        raising=False,
    )
    send_calls = []
    monkeypatch.setattr(
        email_utils,
        "send_email",
        lambda *args: send_calls.append(args) or True,
    )

    sent = email_utils.send_complaint_notification(
        1,
        "A positive campus feedback message.",
        {
            "department_predictions": [{"department": "Others"}],
            "department_review_reason": "Positive sentiment was detected.",
        },
    )

    assert sent is True
    recipient, subject, body = send_calls[0]
    assert recipient == "sender@example.com"
    assert "Manual review needed for CP-0001" in subject
    assert "Positive sentiment was detected." in body
