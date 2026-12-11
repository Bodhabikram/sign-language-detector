import sys
import os
sys.path.insert(0, os.path.dirname(__file__) + '/../')


def test_main_python_files_exist():
    main_files = ['main.py', 'config.py', 'model.py', 'data_loader.py']
    for f in main_files:
        assert os.path.exists(f), f'{f} not found'


def test_config_has_values():
    from config import (
        IMG_SIZE, BATCH_SIZE, EPOCHS,
        LEARNING_RATE, CONFIDENCE_THRESHOLD
    )
    assert IMG_SIZE > 0
    assert BATCH_SIZE > 0
    assert EPOCHS > 0
    assert LEARNING_RATE > 0
    assert CONFIDENCE_THRESHOLD > 0