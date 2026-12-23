#define DUCKDB_API
#include "duckdb/exception.hpp"

namespace alp_bench {

ExceptionFormatValue::ExceptionFormatValue(double d)
    : type(ExceptionFormatValueType::FORMAT_VALUE_TYPE_DOUBLE), dbl_val(d) {}
ExceptionFormatValue::ExceptionFormatValue(int64_t v)
    : type(ExceptionFormatValueType::FORMAT_VALUE_TYPE_INTEGER), int_val(v) {}
ExceptionFormatValue::ExceptionFormatValue(string s)
    : type(ExceptionFormatValueType::FORMAT_VALUE_TYPE_STRING), str_val(std::move(s)) {}
ExceptionFormatValue::ExceptionFormatValue(hugeint_t)
    : type(ExceptionFormatValueType::FORMAT_VALUE_TYPE_INTEGER), int_val(0) {}

Exception::Exception(const string& msg)
    : type(ExceptionType::INVALID), exception_message_(msg), raw_message_(msg) {}
Exception::Exception(ExceptionType t, const string& msg)
    : type(t), exception_message_(msg), raw_message_(msg) {}

const char* Exception::what() const noexcept {
    return exception_message_.c_str();
}

string Exception::ConstructMessageRecursive(const string& msg, vector<ExceptionFormatValue>&) {
    return msg;
}

FatalException::FatalException(ExceptionType t, const string& msg) : Exception(t, msg) {}
InternalException::InternalException(const string& msg) : FatalException(ExceptionType::INTERNAL, msg) {}

} // namespace alp_bench
