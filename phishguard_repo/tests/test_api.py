import unittest

from pydantic import ValidationError

from app.api import EmailPayload


class EmailPayloadTests(unittest.TestCase):
    def test_strips_subject_and_body(self):
        payload = EmailPayload(subject="  Account update  ", body="  Message text  ")

        self.assertEqual(payload.subject, "Account update")
        self.assertEqual(payload.body, "Message text")

    def test_rejects_blank_body(self):
        with self.assertRaises(ValidationError):
            EmailPayload(body="   ")

    def test_rejects_oversized_content_and_out_of_range_threshold(self):
        with self.assertRaises(ValidationError):
            EmailPayload(body="x" * 50_001)
        with self.assertRaises(ValidationError):
            EmailPayload(body="Message", threshold=1.01)


if __name__ == "__main__":
    unittest.main()
