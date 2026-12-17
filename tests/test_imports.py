import unittest

class TestImports(unittest.TestCase):
    def test_core_imports(self):
        try:
            from culler.engine.pipeline import Pipeline  # noqa: F401
            from culler.engine.config import AppConfig  # noqa: F401
            from culler.ai.classification import classify_records  # noqa: F401
        except ImportError as e:
            self.fail(f"Import failed: {e}")

if __name__ == '__main__':
    unittest.main()
