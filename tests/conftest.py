"""
Pytest configuration file for FlexKV tests.
This file contains shared fixtures and setup code for all tests.
"""
# Import fixtures from common_utils so pytest can discover them
from common_utils import model_config, cache_config, test_config
from tests.decode_l3_test_support import cpu_writer, mooncake_sdk
