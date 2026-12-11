import sys
import os
sys.path.insert(0, os.path.dirname(__file__) + '/../')


def test_model_module_files_exist():
    assert os.path.isfile('model.py')
    assert os.path.isfile('cnn_model/model.py')


def test_test_files_directory_structure():
    files = os.listdir('tests')
    assert 'test_data_loader.py' in files
    assert 'test_project_structure.py' in files