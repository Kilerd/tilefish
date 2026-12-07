//! Mapping `tilefish::Error` to Python exceptions in `tilefish.errors`.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use tilefish::Error;

fn raise_class(py: Python<'_>, class_name: &str, message: String) -> PyErr {
    match py
        .import("tilefish.errors")
        .and_then(|m| m.getattr(class_name))
        .and_then(|cls| cls.call1((message.as_str(),)))
    {
        Ok(instance) => PyErr::from_value(instance),
        Err(_) => pyo3::exceptions::PyRuntimeError::new_err(message),
    }
}

pub(crate) fn manifest_err(py: Python<'_>, message: impl Into<String>) -> PyErr {
    raise_class(py, "TilefishManifestError", message.into())
}

pub(crate) fn build_err(py: Python<'_>, message: impl Into<String>) -> PyErr {
    raise_class(py, "TilefishBuildError", message.into())
}

pub(crate) fn runtime_err(py: Python<'_>, message: impl Into<String>) -> PyErr {
    raise_class(py, "TilefishRuntimeError", message.into())
}

pub(crate) fn type_err(py: Python<'_>, message: impl Into<String>) -> PyErr {
    raise_class(py, "TilefishTypeError", message.into())
}

pub(crate) fn to_py_err(py: Python<'_>, err: Error) -> PyErr {
    match err {
        Error::Io { .. }
        | Error::Manifest(_)
        | Error::BadPin(_)
        | Error::PinMismatch { .. }
        | Error::Plan(_)
        | Error::PlanPinMismatch { .. } => manifest_err(py, err.to_string()),
        Error::Precondition { kind, arg, message } => {
            let kwargs = PyDict::new(py);
            let _ = kwargs.set_item("kind", kind.as_str());
            let _ = kwargs.set_item("arg", arg.as_deref());
            match py
                .import("tilefish.errors")
                .and_then(|m| m.getattr("TilefishPreconditionError"))
                .and_then(|cls| cls.call((message.as_str(),), Some(&kwargs)))
            {
                Ok(instance) => PyErr::from_value(instance),
                Err(_) => pyo3::exceptions::PyRuntimeError::new_err(message),
            }
        }
        Error::NoBinary(_)
        | Error::Unsupported(_)
        | Error::Launch(_)
        | Error::Cublas { .. }
        | Error::Cudnn { .. }
        | Error::Driver { .. } => runtime_err(py, err.to_string()),
    }
}
