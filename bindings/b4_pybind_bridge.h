#ifndef MMP_B4_PYBIND_BRIDGE_H
#define MMP_B4_PYBIND_BRIDGE_H

#include "bullet4/common/array.h"
#include "bullet4/common/span.h"
#include "bullet4/common/status.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

template <typename T>
inline b4_Span<const T> b4Span(const std::vector<T>& v)
{
	return b4_Span<const T>(v.empty() ? nullptr : v.data(), static_cast<int>(v.size()));
}

template <typename T>
inline b4_Span<const T> b4Span(const T* ptr, size_t count)
{
	return b4_Span<const T>(count > 0 ? ptr : nullptr, static_cast<int>(count));
}

template <typename T>
inline b4_Array<T> b4Array(const T* ptr, size_t count)
{
	b4_Array<T> out;
	if (count > 0)
	{
		out.resize(static_cast<int>(count));
		for (size_t i = 0; i < count; ++i)
			out[static_cast<int>(i)] = ptr[i];
	}
	return out;
}

template <typename T>
inline b4_Array<T> b4Array(const std::vector<T>& v)
{
	return b4Array(v.data(), v.size());
}

inline void b4CheckLastError()
{
	const b4_Status status = b4_GetLastErrorStatus();
	if (status == B4_OK)
		return;
	const std::string msg = b4_GetLastErrorMessage()[0] ? b4_GetLastErrorMessage() : "Bullet 4 error";
	b4_ClearLastError();
	if (status == B4_ERR_INVALID_ARG)
		throw std::invalid_argument(msg);
	throw std::runtime_error(msg);
}

#endif  // MMP_B4_PYBIND_BRIDGE_H
