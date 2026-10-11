import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from memory import store

class MemoryTests(unittest.TestCase):
    def test_remember_and_recall(self):
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "test.sqlite3"

            with patch.object(store, "DB_PATH", db_path):
                store.remember("Sakha is being built from scratch.")
                results = store.recall("built")

                self.assertEqual(len(results), 1)
                self.assertIn("from scratch", results[0]["content"])

    def test_conversation_history(self):
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "test.sqlite3"

            with patch.object(store, "DB_PATH", db_path):
                store.save_message("user", "Remember my project.")
                results = store.search_messages("project")

                self.assertEqual(len(results), 1)
                self.assertEqual(results[0]["role"], "user")

if __name__=="__main__":
    unittest.main()    