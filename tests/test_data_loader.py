import sys
import os
sys.path.insert(0, os.path.dirname(__file__) + '/../')

import json


def test_tests_directory_exists():
    assert os.path.isdir('tests')


def test_python_files_in_tests():
    files = [f for f in os.listdir('tests') if f.endswith('.py')]
    assert len(files) > 0