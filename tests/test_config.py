import sys
import os
sys.path.insert(0, os.path.dirname(__file__) + '/../')


def test_config_file_exists():
    assert os.path.isfile('config.py')


def test_tests_directory_structure():
    assert os.path.isdir('tests')
    test_files = [f for f in os.listdir('tests') if f.endswith('.py')]
    assert len(test_files) >= 2