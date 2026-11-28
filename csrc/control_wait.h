#pragma once

#include <pybind11/pybind11.h>

namespace flexkv {

void register_control_wait_bindings(pybind11::module_& m);

}  // namespace flexkv
