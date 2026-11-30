import unittest

from src.features import extract_url_and_text_features


class EmailFeatureTests(unittest.TestCase):
    def test_extracts_url_signals_and_removes_markup_and_links_from_text(self):
        features = extract_url_and_text_features(
            "URGENT account notice",
            "<p>Verify your password at http://192.0.2.1/login</p>",
        )

        self.assertEqual(features["url_count"], 1)
        self.assertEqual(features["has_ip_url"], 1)
        self.assertEqual(features["non_https_flag"], 1)
        self.assertEqual(features["credential_keyword_count"], 3)
        self.assertNotIn("192", features["clean_text"])
        self.assertNotIn("http", features["clean_text"])


if __name__ == "__main__":
    unittest.main()
