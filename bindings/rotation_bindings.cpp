// metamorphysics.Rotation and metamorphysics.Slerp: the part of scipy.spatial.transform's API the Python examples use,
// so they do not need scipy. Double precision on the CPU: the examples convert tens of rotations at a time, at setup,
// for UI readouts, picking and calibration fits, never inside a simulation step, so a kernel launch and the copies
// would cost more than the math.
//
// Conventions are scipy's: quaternions are scalar last (x, y, z, w); lowercase Euler axes ("xyz") are extrinsic,
// uppercase ("XYZ") intrinsic; a Rotation is one rotation ("single") or a 1-D stack of them; p * q applies q first.
// The algorithms are scipy 1.18's (from_matrix orthogonalizes a non-orthogonal matrix, as_euler is Bernardes and
// Viollet's quaternion method), so results match it to rounding; an eigenvector's sign (mean) may differ, which is
// the same rotation.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

using Quat = std::array<double, 4>;  // x, y, z, w
using Vec3 = std::array<double, 3>;
using Mat3 = std::array<double, 9>;  // row major
using In = py::array_t<double, py::array::c_style | py::array::forcecast>;
const double kPi = 3.14159265358979323846;

struct Rotation
{
	std::vector<Quat> quats;
	bool single = false;
};

std::string shapeOf(const py::array& a)
{
	std::string s = "(";
	for (py::ssize_t d = 0; d < a.ndim(); ++d) s += (d ? ", " : "") + std::to_string(a.shape(d));
	return s + (a.ndim() == 1 ? ",)" : ")");
}

Quat compose(const Quat& p, const Quat& q)
{
	return {p[3] * q[0] + q[3] * p[0] + (p[1] * q[2] - p[2] * q[1]),
	        p[3] * q[1] + q[3] * p[1] + (p[2] * q[0] - p[0] * q[2]),
	        p[3] * q[2] + q[3] * p[2] + (p[0] * q[1] - p[1] * q[0]),
	        p[3] * q[3] - p[0] * q[0] - p[1] * q[1] - p[2] * q[2]};
}

Quat inverse(const Quat& q) { return {-q[0], -q[1], -q[2], q[3]}; }

Quat normalized(Quat q)
{
	double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
	if (!(n > 0) || !std::isfinite(n)) throw py::value_error("Found zero norm quaternions in `quat`.");
	for (double& c : q) c /= n;
	return q;
}

// The sign with w >= 0 (and, for w == 0, the first nonzero of x, y, z positive): scipy's canonical form.
Quat canonical(const Quat& q)
{
	bool flip = q[3] < 0 || (q[3] == 0 && (q[0] < 0 || (q[0] == 0 && (q[1] < 0 || (q[1] == 0 && q[2] < 0)))));
	return flip ? Quat{-q[0], -q[1], -q[2], -q[3]} : q;
}

Mat3 toMatrix(const Quat& q)
{
	double x = q[0], y = q[1], z = q[2], w = q[3];
	double x2 = x * x, y2 = y * y, z2 = z * z, w2 = w * w;
	double xy = x * y, zw = z * w, xz = x * z, yw = y * w, yz = y * z, xw = x * w;
	return {x2 - y2 - z2 + w2, 2 * (xy - zw), 2 * (xz + yw),
	        2 * (xy + zw), -x2 + y2 - z2 + w2, 2 * (yz - xw),
	        2 * (xz - yw), 2 * (yz + xw), -x2 - y2 + z2 + w2};
}

// Cyclic Jacobi eigen-decomposition of a small symmetric matrix: eigenvalues w, eigenvectors the columns of v.
template <int N>
void symmetricEigen(std::array<double, N * N> a, std::array<double, N>& w, std::array<double, N * N>& v)
{
	for (int i = 0; i < N * N; ++i) v[i] = (i % (N + 1) == 0) ? 1. : 0.;
	double total = 0;
	for (double x : a) total += x * x;
	for (int sweep = 0; sweep < 64; ++sweep)
	{
		double off = 0;
		for (int p = 0; p < N; ++p)
			for (int q = p + 1; q < N; ++q) off += a[p * N + q] * a[p * N + q];
		if (off <= 1e-34 * total) break;
		for (int p = 0; p < N; ++p)
			for (int q = p + 1; q < N; ++q)
			{
				double apq = a[p * N + q];
				if (apq == 0) continue;
				double theta = (a[q * N + q] - a[p * N + p]) / (2 * apq);
				double t = (theta >= 0 ? 1. : -1.) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
				double c = 1 / std::sqrt(t * t + 1), s = t * c;
				for (int k = 0; k < N; ++k)
				{
					double akp = a[k * N + p], akq = a[k * N + q];
					a[k * N + p] = c * akp - s * akq;
					a[k * N + q] = s * akp + c * akq;
				}
				for (int k = 0; k < N; ++k)
				{
					double apk = a[p * N + k], aqk = a[q * N + k];
					a[p * N + k] = c * apk - s * aqk;
					a[q * N + k] = s * apk + c * aqk;
				}
				for (int k = 0; k < N; ++k)
				{
					double vkp = v[k * N + p], vkq = v[k * N + q];
					v[k * N + p] = c * vkp - s * vkq;
					v[k * N + q] = s * vkp + c * vkq;
				}
			}
	}
	for (int i = 0; i < N; ++i) w[i] = a[i * N + i];
}

// The unit eigenvector of a symmetric 4x4 matrix with the largest eigenvalue.
std::array<double, 4> largestEigenvector(const std::array<double, 16>& k)
{
	std::array<double, 4> w;
	std::array<double, 16> v;
	symmetricEigen<4>(k, w, v);
	int best = int(std::max_element(w.begin(), w.end()) - w.begin());
	return {v[0 * 4 + best], v[1 * 4 + best], v[2 * 4 + best], v[3 * 4 + best]};
}

Quat fromOrthogonalMatrix(const Mat3& m)
{
	double trace = m[0] + m[4] + m[8];
	double decision[4] = {m[0], m[4], m[8], trace};
	int choice = 0;
	for (int i = 1; i < 4; ++i)
		if (decision[i] > decision[choice]) choice = i;
	Quat q;
	if (choice == 3)
		q = {m[7] - m[5], m[2] - m[6], m[3] - m[1], 1 + trace};
	else
	{
		int i = choice, j = (i + 1) % 3, k = (j + 1) % 3;
		q[i] = 1 - trace + 2 * m[i * 3 + i];
		q[j] = m[j * 3 + i] + m[i * 3 + j];
		q[k] = m[k * 3 + i] + m[i * 3 + k];
		q[3] = m[k * 3 + j] - m[j * 3 + k];
	}
	return normalized(q);
}

// As scipy: a matrix with a non-positive determinant is rejected; one that is not orthogonal (its Gram matrix off the
// identity by more than numpy.isclose(atol=1e-12) allows) is replaced by the nearest rotation, U V^T of its SVD,
// computed here as M (M^T M)^-1/2.
Quat fromMatrix(Mat3 m, py::ssize_t index)
{
	double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
	if (!(det > 0))
		throw py::value_error("Non-positive determinant (left-handed or null coordinate frame) in rotation matrix " +
		                      std::to_string(index) + ".");
	bool orthogonal = true;
	for (int i = 0; i < 3 && orthogonal; ++i)
		for (int j = 0; j < 3; ++j)
		{
			double g = m[i * 3] * m[j * 3] + m[i * 3 + 1] * m[j * 3 + 1] + m[i * 3 + 2] * m[j * 3 + 2];
			double target = i == j ? 1. : 0.;
			if (!(std::fabs(g - target) <= 1e-12 + 1e-5 * std::fabs(target))) { orthogonal = false; break; }
		}
	if (!orthogonal)
	{
		std::array<double, 9> mtm{};
		for (int i = 0; i < 3; ++i)
			for (int j = 0; j < 3; ++j)
				for (int k = 0; k < 3; ++k) mtm[i * 3 + j] += m[k * 3 + i] * m[k * 3 + j];
		std::array<double, 3> w;
		std::array<double, 9> v;
		symmetricEigen<3>(mtm, w, v);
		std::array<double, 9> inv_sqrt{};  // V diag(w^-1/2) V^T
		for (int i = 0; i < 3; ++i)
			for (int j = 0; j < 3; ++j)
				for (int k = 0; k < 3; ++k) inv_sqrt[i * 3 + j] += v[i * 3 + k] * v[j * 3 + k] / std::sqrt(w[k]);
		Mat3 r{};
		for (int i = 0; i < 3; ++i)
			for (int j = 0; j < 3; ++j)
				for (int k = 0; k < 3; ++k) r[i * 3 + j] += m[i * 3 + k] * inv_sqrt[k * 3 + j];
		m = r;
	}
	return fromOrthogonalMatrix(m);
}

Quat fromRotvec(const double* r)
{
	double angle = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
	double a2 = angle * angle;
	double scale = angle <= 1e-3 ? 0.5 - a2 / 48 + a2 * a2 / 3840 : std::sin(angle / 2) / angle;
	return {r[0] * scale, r[1] * scale, r[2] * scale, std::cos(angle / 2)};
}

Vec3 toRotvec(const Quat& quat)
{
	Quat q = canonical(quat);
	double angle = 2 * std::atan2(std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]), q[3]);
	double a2 = angle * angle;
	double scale = angle <= 1e-3 ? 2 + a2 / 12 + 7 * a2 * a2 / 2880 : angle / std::sin(angle / 2);
	return {q[0] * scale, q[1] * scale, q[2] * scale};
}

double magnitudeOf(const Quat& q) { return 2 * std::atan2(std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]), std::fabs(q[3])); }

struct EulerSeq
{
	int axes[3];
	int count;
	bool extrinsic;
};

EulerSeq parseSeq(const std::string& seq, bool needThree)
{
	if (needThree ? seq.size() != 3 : (seq.empty() || seq.size() > 3))
		throw py::value_error(needThree ? "Expected 3 axes, got " + seq + "."
		                                : "Expected axis specification to be a non-empty string of up to 3 characters, got " + seq);
	EulerSeq s;
	s.count = int(seq.size());
	bool lower = std::all_of(seq.begin(), seq.end(), [](char c) { return c >= 'x' && c <= 'z'; });
	bool upper = std::all_of(seq.begin(), seq.end(), [](char c) { return c >= 'X' && c <= 'Z'; });
	if (!lower && !upper) throw py::value_error("Expected axes from `seq` to be from ['x', 'y', 'z'] or ['X', 'Y', 'Z'], got " + seq);
	for (int i = 0; i < s.count; ++i) s.axes[i] = lower ? seq[i] - 'x' : seq[i] - 'X';
	for (int i = 0; i + 1 < s.count; ++i)
		if (s.axes[i] == s.axes[i + 1]) throw py::value_error("Expected consecutive axes to be different, got " + seq);
	s.extrinsic = lower;
	return s;
}

Quat elementary(int axis, double angle)
{
	Quat q{0, 0, 0, std::cos(angle / 2)};
	q[axis] = std::sin(angle / 2);
	return q;
}

double wrapAngle(double a)  // into [-pi, pi], as scipy's numpy (Cython) backend: pi stays pi
{
	return a < -kPi ? a + 2 * kPi : (a > kPi ? a - 2 * kPi : a);
}

// Bernardes and Viollet, "Quaternion to Euler angles conversion: a direct, general and computationally efficient
// method" (2022), as scipy implements it. Returns false at a gimbal lock (the third angle is then set to zero).
bool toEuler(const Quat& q, const EulerSeq& seq, double* out)
{
	int i = seq.axes[0], j = seq.axes[1], k = seq.axes[2];
	if (!seq.extrinsic) std::swap(i, k);
	bool symmetric = i == k;
	if (symmetric) k = 3 - i - j;
	double sign = double((i - j) * (j - k) * (k - i) / 2);
	double a, b, c, d;
	if (symmetric)
	{
		a = q[3]; b = q[i]; c = q[j]; d = q[k] * sign;
	}
	else
	{
		a = q[3] - q[j]; b = q[i] + q[k] * sign; c = q[j] + q[3]; d = q[k] * sign - q[i];
	}
	const double eps = 1e-7;
	double halfSum = std::atan2(b, a), halfDiff = std::atan2(d, c);
	double angles[3] = {0, 2 * std::atan2(std::hypot(c, d), std::hypot(a, b)), 0};
	bool case1 = std::fabs(angles[1]) <= eps, case2 = std::fabs(angles[1] - kPi) <= eps, case0 = !(case1 || case2);
	angles[0] = case1 ? 2 * halfSum : 2 * halfDiff * (seq.extrinsic ? -1 : 1);
	int first = seq.extrinsic ? 0 : 2, third = seq.extrinsic ? 2 : 0;
	if (case0) angles[first] = halfSum - halfDiff;
	double a3 = case0 ? halfSum + halfDiff : angles[third];
	if (!symmetric)
	{
		a3 *= sign;
		angles[1] -= kPi / 2;
	}
	angles[third] = a3;
	for (int n = 0; n < 3; ++n) out[n] = wrapAngle(angles[n]);
	return case0;
}

// Arrays out, numpy-shaped like scipy's: (k,) for a single rotation, (n, k) for a stack.
py::array_t<double> rows(const Rotation& r, int k)
{
	std::vector<py::ssize_t> shape;
	if (!r.single) shape.push_back(py::ssize_t(r.quats.size()));
	if (k == 9) { shape.push_back(3); shape.push_back(3); }
	else shape.push_back(k);
	return py::array_t<double>(shape);
}

Rotation stack(std::vector<Quat> quats, bool single = false)
{
	Rotation r;
	r.quats = std::move(quats);
	r.single = single;
	return r;
}

size_t countOrOne(py::ssize_t n) { return n < 0 ? 1 : size_t(n); }

// Leading count of an (n, k) input, or -1 for a single (k,) one; throws for anything else.
py::ssize_t countOf(const In& a, int k, const char* name)
{
	if (a.ndim() == 1 && a.shape(0) == k) return -1;
	if (a.ndim() == 2 && a.shape(1) == k) return a.shape(0);
	throw py::value_error(std::string("Expected `") + name + "` to have shape (" + std::to_string(k) + ",) or (N, " + std::to_string(k) +
	                      "), got " + shapeOf(a) + ".");
}

// The number of results of combining n with m elementwise (one of them may be 1), as numpy broadcasting.
size_t broadcast(size_t n, size_t m, const char* what)
{
	if (n == m || m == 1) return n;
	if (n == 1) return m;
	throw py::value_error(std::string("Expected equal numbers of rotations and ") + what + " (or one of either), got " + std::to_string(n) +
	                      " and " + std::to_string(m) + ".");
}

Rotation fromQuat(const In& quat, bool scalarFirst)
{
	py::ssize_t n = countOf(quat, 4, "quat");
	const double* p = quat.data();
	std::vector<Quat> quats(countOrOne(n));
	for (size_t i = 0; i < quats.size(); ++i, p += 4)
		quats[i] = normalized(scalarFirst ? Quat{p[1], p[2], p[3], p[0]} : Quat{p[0], p[1], p[2], p[3]});
	return stack(std::move(quats), n < 0);
}

Rotation fromMatrices(const In& matrix)
{
	bool single = matrix.ndim() == 2;
	if (!((matrix.ndim() == 2 || matrix.ndim() == 3) && matrix.shape(matrix.ndim() - 1) == 3 && matrix.shape(matrix.ndim() - 2) == 3))
		throw py::value_error("Expected `matrix` to have shape (3, 3) or (N, 3, 3), got " + shapeOf(matrix) + ".");
	size_t n = single ? 1 : size_t(matrix.shape(0));
	const double* p = matrix.data();
	std::vector<Quat> quats(n);
	for (size_t i = 0; i < n; ++i, p += 9)
	{
		Mat3 m;
		std::copy(p, p + 9, m.begin());
		quats[i] = fromMatrix(m, py::ssize_t(i));
	}
	return stack(std::move(quats), single);
}

Rotation fromRotvecs(const In& rotvec, bool degrees)
{
	py::ssize_t n = countOf(rotvec, 3, "rotvec");
	const double* p = rotvec.data();
	std::vector<Quat> quats(countOrOne(n));
	for (size_t i = 0; i < quats.size(); ++i, p += 3)
	{
		double r[3] = {p[0], p[1], p[2]};
		if (degrees)
			for (double& c : r) c *= kPi / 180;
		quats[i] = fromRotvec(r);
	}
	return stack(std::move(quats), n < 0);
}

// The rotation has the shape atleast_1d(angles).shape[:-1], as in scipy 1.18; a 1-D array of several angles for a
// one-axis seq is a stack, as older scipy took it.
Rotation fromEuler(const std::string& seqText, const In& angles, bool degrees)
{
	EulerSeq seq = parseSeq(seqText, false);
	size_t n;
	bool single;
	if (angles.ndim() == 0 || (angles.ndim() == 1 && angles.shape(0) == seq.count)) { n = 1; single = true; }
	else if (angles.ndim() == 1 && seq.count == 1) { n = size_t(angles.shape(0)); single = false; }
	else if (angles.ndim() == 2 && angles.shape(1) == seq.count) { n = size_t(angles.shape(0)); single = false; }
	else
		throw py::value_error("Expected last dimension of `angles` to match number of sequence axes specified, got " + shapeOf(angles) +
		                      " for " + seqText + ".");
	const double* p = angles.data();
	double unit = degrees ? kPi / 180 : 1.;
	std::vector<Quat> quats(n);
	for (size_t r = 0; r < n; ++r, p += seq.count)
	{
		Quat q = elementary(seq.axes[0], p[0] * unit);
		for (int a = 1; a < seq.count; ++a)
		{
			Quat e = elementary(seq.axes[a], p[a] * unit);
			q = seq.extrinsic ? compose(e, q) : compose(q, e);
		}
		quats[r] = q;
	}
	return stack(std::move(quats), single);
}

Rotation multiply(const Rotation& p, const Rotation& q)
{
	size_t n = broadcast(p.quats.size(), q.quats.size(), "rotations");
	std::vector<Quat> quats(n);
	for (size_t i = 0; i < n; ++i)
		quats[i] = compose(p.quats[p.quats.size() == 1 ? 0 : i], q.quats[q.quats.size() == 1 ? 0 : i]);
	return stack(std::move(quats), p.single && q.single);
}

// Our Rotation, or a scipy.spatial.transform.Rotation (anything with as_quat() and single, so scipy is never
// imported here) read through its quaternions; false for anything else. The two types then mix in one process: a
// module still on scipy may hand its rotations to one on these.
bool asRotation(const py::handle& obj, Rotation& out)
{
	if (py::isinstance<Rotation>(obj))
	{
		out = obj.cast<Rotation>();
		return true;
	}
	if (!py::hasattr(obj, "as_quat") || !py::hasattr(obj, "single")) return false;
	In quat = In::ensure(obj.attr("as_quat")());
	if (!quat || quat.ndim() > 2)
		throw py::value_error("Only single rotations and 1-D stacks of them convert to metamorphysics.Rotation.");
	out = fromQuat(quat, false);
	out.single = obj.attr("single").cast<bool>();
	return true;
}

Rotation requireRotation(const py::handle& obj, const char* what)
{
	Rotation r;
	if (!asRotation(obj, r))
		throw py::type_error(std::string(what) + " must be a metamorphysics.Rotation or scipy.spatial.transform.Rotation, got " +
		                     py::str(py::type::of(obj)).cast<std::string>());
	return r;
}

Rotation take(const Rotation& r, const std::vector<py::ssize_t>& indices)
{
	std::vector<Quat> quats;
	quats.reserve(indices.size());
	for (py::ssize_t i : indices) quats.push_back(r.quats[size_t(i)]);
	return stack(std::move(quats));
}

py::object getItem(const Rotation& r, const py::object& index)
{
	if (r.single) throw py::type_error("Single rotation is not subscriptable.");
	py::ssize_t n = py::ssize_t(r.quats.size());
	if (PySlice_Check(index.ptr()))
	{
		py::ssize_t start, stop, step, length;
		if (!py::reinterpret_borrow<py::slice>(index).compute(n, &start, &stop, &step, &length)) throw py::error_already_set();
		std::vector<py::ssize_t> indices(static_cast<size_t>(length));
		for (py::ssize_t k = 0; k < length; ++k) indices[size_t(k)] = start + k * step;
		return py::cast(take(r, indices));
	}
	// (numpy arrays all define __index__, which only 0-d integer ones honour)
	bool array = py::isinstance<py::array>(index);
	if (PyIndex_Check(index.ptr()) && (!array || py::reinterpret_borrow<py::array>(index).ndim() == 0))
	{
		py::ssize_t i = index.cast<py::ssize_t>();
		if (i < -n || i >= n) throw py::index_error("index " + std::to_string(i) + " is out of bounds for " + std::to_string(n) + " rotations");
		return py::cast(stack({r.quats[size_t(i < 0 ? i + n : i)]}, true));
	}
	py::array a = py::array::ensure(index);
	if (!a || a.ndim() != 1) throw py::type_error("Rotations are indexed by an integer, a slice, or a 1-D integer or boolean array.");
	std::vector<py::ssize_t> indices;
	if (a.dtype().kind() == 'b')
	{
		if (a.shape(0) != n) throw py::index_error("boolean index has " + std::to_string(a.shape(0)) + " entries for " + std::to_string(n) + " rotations");
		auto mask = py::array_t<bool, py::array::c_style | py::array::forcecast>::ensure(a);
		for (py::ssize_t i = 0; i < n; ++i)
			if (mask.data()[i]) indices.push_back(i);
	}
	else
	{
		auto ints = py::array_t<py::ssize_t, py::array::c_style | py::array::forcecast>::ensure(a);
		if (!ints) throw py::type_error("Rotations are indexed by an integer, a slice, or a 1-D integer or boolean array.");
		for (py::ssize_t k = 0; k < ints.shape(0); ++k)
		{
			py::ssize_t i = ints.data()[k];
			if (i < -n || i >= n) throw py::index_error("index " + std::to_string(i) + " is out of bounds for " + std::to_string(n) + " rotations");
			indices.push_back(i < 0 ? i + n : i);
		}
	}
	return py::cast(take(r, indices));
}

// The rotation C (applied to b) that best matches a: minimal sum of w |a - C b|^2. One pair: the smallest rotation
// turning b's direction onto a's (scipy's primary-vector path); several: the quaternion method of Horn (1987), the
// same optimum as scipy's SVD (Kabsch).
py::tuple alignVectors(const In& aIn, const In& bIn, const py::object& weightsIn, bool returnSensitivity)
{
	if (returnSensitivity) throw py::value_error("metamorphysics.Rotation.align_vectors does not compute the sensitivity matrix.");
	py::ssize_t na = countOf(aIn, 3, "a"), nb = countOf(bIn, 3, "b");
	if (na != nb) throw py::value_error("Expected inputs `a` and `b` to have same shapes, got " + shapeOf(aIn) + " and " + shapeOf(bIn) + ".");
	size_t n = countOrOne(na);
	std::vector<double> w(n, 1.);
	if (!weightsIn.is_none())
	{
		In weights = In::ensure(weightsIn);
		if (!weights || weights.ndim() != 1 || (n > 1 && size_t(weights.shape(0)) != n))
			throw py::value_error("Expected `weights` to have one value per vector pair.");
		for (size_t i = 0; i < n; ++i)
		{
			w[i] = weights.data()[n > 1 ? i : 0];
			if (w[i] < 0) throw py::value_error("`weights` may not contain negative values");
			if (std::isinf(w[i]) && n > 1) throw py::value_error("metamorphysics.Rotation.align_vectors does not take infinite weights.");
		}
	}
	const double *a = aIn.data(), *b = bIn.data();
	Quat q;
	if (n == 1)
	{
		double la = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]), lb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
		if (la == 0 || lb == 0) throw py::value_error("Cannot align zero length primary vectors");
		Vec3 ua{a[0] / la, a[1] / la, a[2] / la}, ub{b[0] / lb, b[1] / lb, b[2] / lb};
		Vec3 cross{ub[1] * ua[2] - ub[2] * ua[1], ub[2] * ua[0] - ub[0] * ua[2], ub[0] * ua[1] - ub[1] * ua[0]};
		double crossNorm = std::sqrt(cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]);
		double theta = std::atan2(crossNorm, ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2]);
		const double tolerance = 1e-3;
		Quat flipQuat{0, 0, 0, 1};
		if (kPi - theta < tolerance)
		{
			// Near pi x/sin(x) diverges: turn by pi about an axis normal to a (any one, for antiparallel vectors), then back
			// by the small pi - theta.
			Vec3 r = cross;
			if (crossNorm == 0)
			{
				int i = 0;
				for (int k = 1; k < 3; ++k)
					if (std::fabs(ua[k]) < std::fabs(ua[i])) i = k;
				r = {i == 1 ? ua[2] : (i == 2 ? -ua[1] : 0.), i == 2 ? ua[0] : (i == 0 ? -ua[2] : 0.), i == 0 ? ua[1] : (i == 1 ? -ua[0] : 0.)};
			}
			double rn = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
			double flipVec[3] = {r[0] / rn * kPi, r[1] / rn * kPi, r[2] / rn * kPi};
			flipQuat = fromRotvec(flipVec);
			theta = kPi - theta;
			cross = {-cross[0], -cross[1], -cross[2]};
		}
		double t2 = theta * theta;
		double scale = std::fabs(theta) < tolerance ? 1 + t2 / 6 + t2 * t2 * 7 / 360 : theta / std::sin(theta);
		double rv[3] = {cross[0] * scale, cross[1] * scale, cross[2] * scale};
		q = compose(fromRotvec(rv), flipQuat);
	}
	else
	{
		double s[9] = {};  // S = sum w b a^T
		for (size_t k = 0; k < n; ++k)
			for (int i = 0; i < 3; ++i)
				for (int j = 0; j < 3; ++j) s[i * 3 + j] += w[k] * b[k * 3 + i] * a[k * 3 + j];
		double sxx = s[0], sxy = s[1], sxz = s[2], syx = s[3], syy = s[4], syz = s[5], szx = s[6], szy = s[7], szz = s[8];
		std::array<double, 16> horn = {sxx + syy + szz, syz - szy, szx - sxz, sxy - syx,
		                               syz - szy, sxx - syy - szz, sxy + syx, szx + sxz,
		                               szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy,
		                               sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz};
		std::array<double, 4> e = largestEigenvector(horn);  // (w, x, y, z)
		q = normalized({e[1], e[2], e[3], e[0]});
	}
	Mat3 m = toMatrix(q);
	double ssd = 0;
	for (size_t k = 0; k < n; ++k)
		for (int i = 0; i < 3; ++i)
		{
			double d = a[k * 3 + i] - (m[i * 3] * b[k * 3] + m[i * 3 + 1] * b[k * 3 + 1] + m[i * 3 + 2] * b[k * 3 + 2]);
			ssd += (std::isinf(w[k]) ? 1. : w[k]) * d * d;
		}
	return py::make_tuple(stack({q}, true), std::sqrt(ssd));
}

py::array_t<double> apply(const Rotation& r, const In& vectors, bool inverse)
{
	py::ssize_t nv = countOf(vectors, 3, "vectors");
	size_t n = broadcast(r.quats.size(), countOrOne(nv), "vectors");
	bool single = r.single && nv < 0;
	std::vector<py::ssize_t> shape;
	if (!single) shape.push_back(py::ssize_t(n));
	shape.push_back(3);
	py::array_t<double> out(shape);
	double* o = out.mutable_data();
	const double* v = vectors.data();
	Mat3 m{};
	for (size_t i = 0; i < n; ++i)
	{
		if (i == 0 || r.quats.size() > 1) m = toMatrix(r.quats[r.quats.size() == 1 ? 0 : i]);
		const double* x = v + (nv < 0 || nv == 1 ? 0 : 3 * i);
		for (int row = 0; row < 3; ++row)
			o[3 * i + row] = inverse ? m[row] * x[0] + m[3 + row] * x[1] + m[6 + row] * x[2]
			                         : m[row * 3] * x[0] + m[row * 3 + 1] * x[1] + m[row * 3 + 2] * x[2];
	}
	return out;
}

Rotation mean(const Rotation& r, const py::object& weightsIn)
{
	size_t n = r.quats.size();
	if (n == 0) throw py::value_error("Mean of an empty rotation set is undefined.");
	std::vector<double> w(n, 1.);
	if (!weightsIn.is_none())
	{
		In weights = In::ensure(weightsIn);
		if (!weights || weights.ndim() > 1 || (weights.ndim() == 1 && size_t(weights.shape(0)) != n && weights.shape(0) != 1))
			throw py::value_error("Expected `weights` to be broadcastable to " + std::to_string(n) + " rotations.");
		bool one = weights.ndim() == 0 || weights.shape(0) == 1;
		for (size_t i = 0; i < n; ++i)
		{
			w[i] = weights.data()[one ? 0 : i];
			if (w[i] < 0) throw py::value_error("`weights` must be non-negative.");
		}
	}
	std::array<double, 16> k{};
	for (size_t i = 0; i < n; ++i)
		for (int a = 0; a < 4; ++a)
			for (int b = 0; b < 4; ++b) k[a * 4 + b] += w[i] * r.quats[i][a] * r.quats[i][b];
	std::array<double, 4> e = largestEigenvector(k);
	return stack({{e[0], e[1], e[2], e[3]}}, true);
}

struct Slerp
{
	std::vector<double> times;
	Rotation rotations;            // all but the last key
	std::vector<Vec3> rotvecs;     // from each key to the next
};

Slerp makeSlerp(const In& times, const Rotation& rotations)
{
	if (rotations.single || rotations.quats.size() <= 1) throw py::value_error("`rotations` must be a sequence of at least 2 rotations.");
	if (times.ndim() != 1)
		throw py::value_error("Expected times to be specified in a 1 dimensional array, got " + std::to_string(times.ndim()) + " dimensions.");
	size_t n = rotations.quats.size();
	if (size_t(times.shape(0)) != n)
		throw py::value_error("Expected number of rotations to be equal to number of timestamps given, got " + std::to_string(n) +
		                      " rotations and " + std::to_string(times.shape(0)) + " timestamps.");
	Slerp s;
	s.times.assign(times.data(), times.data() + n);
	for (size_t i = 0; i + 1 < n; ++i)
		if (!(s.times[i + 1] > s.times[i])) throw py::value_error("Times must be in strictly increasing order.");
	s.rotations.quats.assign(rotations.quats.begin(), rotations.quats.end() - 1);
	for (size_t i = 0; i + 1 < n; ++i) s.rotvecs.push_back(toRotvec(compose(inverse(rotations.quats[i]), rotations.quats[i + 1])));
	return s;
}

Rotation interpolate(const Slerp& s, const In& times)
{
	if (times.ndim() > 1) throw py::value_error("`times` must be at most 1-dimensional.");
	bool single = times.ndim() == 0;
	size_t n = single ? 1 : size_t(times.shape(0));
	std::vector<Quat> quats(n);
	for (size_t k = 0; k < n; ++k)
	{
		double t = times.data()[k];
		// searchsorted(times, t) - 1, with t == times[0] in the first interval
		py::ssize_t i = py::ssize_t(std::lower_bound(s.times.begin(), s.times.end(), t) - s.times.begin()) - 1;
		if (t == s.times[0]) i = 0;
		if (i < 0 || i > py::ssize_t(s.rotations.quats.size()) - 1)
			throw py::value_error("Interpolation times must be within the range [" + std::to_string(s.times.front()) + ", " +
			                      std::to_string(s.times.back()) + "], both inclusive.");
		double alpha = (t - s.times[size_t(i)]) / (s.times[size_t(i) + 1] - s.times[size_t(i)]);
		const Vec3& r = s.rotvecs[size_t(i)];
		double step[3] = {r[0] * alpha, r[1] * alpha, r[2] * alpha};
		quats[k] = compose(s.rotations.quats[size_t(i)], fromRotvec(step));
	}
	return stack(std::move(quats), single);
}

}  // namespace

void bindRotation(py::module_& m)
{
	py::class_<Rotation>(m, "Rotation", py::module_local(),
	                     "Rotations in 3 dimensions: scipy.spatial.transform.Rotation's API (the part the examples use), native.\n"
	                     "Quaternions are scalar last (x, y, z, w); lowercase Euler axes are extrinsic, uppercase intrinsic.")
	    .def_static("from_quat", &fromQuat, py::arg("quat"), py::kw_only(), py::arg("scalar_first") = false,
	                "From quaternions, (4,) or (N, 4), normalized.")
	    .def_static("from_matrix", &fromMatrices, py::arg("matrix"), "From rotation matrices, (3, 3) or (N, 3, 3).")
	    .def_static("from_rotvec", &fromRotvecs, py::arg("rotvec"), py::arg("degrees") = false, "From rotation vectors (axis times angle).")
	    .def_static("from_euler", &fromEuler, py::arg("seq"), py::arg("angles"), py::arg("degrees") = false,
	                "From Euler angles about the axes of seq: 'xyz' extrinsic, 'XYZ' intrinsic.")
	    .def_static("identity", [](const py::object& num) {
		    if (num.is_none()) return stack({Quat{0, 0, 0, 1}}, true);
		    py::ssize_t n = num.cast<py::ssize_t>();
		    if (n < 0) throw py::value_error("num must be non-negative");
		    return stack(std::vector<Quat>(size_t(n), Quat{0, 0, 0, 1}));
	    }, py::arg("num") = py::none())
	    .def_static("concatenate", [](const py::iterable& rotations) {
		    std::vector<Quat> quats;
		    for (const py::handle& item : rotations)
		    {
			    Rotation r = requireRotation(item, "Each of `rotations`");
			    quats.insert(quats.end(), r.quats.begin(), r.quats.end());
		    }
		    return stack(std::move(quats));
	    }, py::arg("rotations"), "One stack of rotations (ours or scipy's).")
	    .def_static("align_vectors", &alignVectors, py::arg("a"), py::arg("b"), py::arg("weights") = py::none(),
	                py::arg("return_sensitivity") = false,
	                "(rotation, rssd): the rotation applied to b that best matches a. For one pair, the smallest such rotation.")
	    .def("as_quat", [](const Rotation& r, bool canon, bool scalarFirst) {
		    py::array_t<double> out = rows(r, 4);
		    double* o = out.mutable_data();
		    for (size_t i = 0; i < r.quats.size(); ++i, o += 4)
		    {
			    Quat q = canon ? canonical(r.quats[i]) : r.quats[i];
			    if (scalarFirst) q = {q[3], q[0], q[1], q[2]};
			    std::copy(q.begin(), q.end(), o);
		    }
		    return out;
	    }, py::arg("canonical") = false, py::kw_only(), py::arg("scalar_first") = false)
	    .def("as_matrix", [](const Rotation& r) {
		    py::array_t<double> out = rows(r, 9);
		    double* o = out.mutable_data();
		    for (size_t i = 0; i < r.quats.size(); ++i, o += 9)
		    {
			    Mat3 m = toMatrix(r.quats[i]);
			    std::copy(m.begin(), m.end(), o);
		    }
		    return out;
	    })
	    .def("as_rotvec", [](const Rotation& r, bool degrees) {
		    py::array_t<double> out = rows(r, 3);
		    double* o = out.mutable_data();
		    for (size_t i = 0; i < r.quats.size(); ++i, o += 3)
		    {
			    Vec3 v = toRotvec(r.quats[i]);
			    for (int k = 0; k < 3; ++k) o[k] = degrees ? v[k] * 180 / kPi : v[k];
		    }
		    return out;
	    }, py::arg("degrees") = false)
	    .def("as_euler", [](const Rotation& r, const std::string& seqText, bool degrees, bool suppressWarnings) {
		    EulerSeq seq = parseSeq(seqText, true);
		    py::array_t<double> out = rows(r, 3);
		    double* o = out.mutable_data();
		    bool locked = false;
		    for (size_t i = 0; i < r.quats.size(); ++i, o += 3)
		    {
			    locked |= !toEuler(r.quats[i], seq, o);
			    if (degrees)
				    for (int k = 0; k < 3; ++k) o[k] *= 180 / kPi;
		    }
		    if (locked && !suppressWarnings &&
		        PyErr_WarnEx(PyExc_UserWarning, "Gimbal lock detected. Setting third angle to zero since it is not possible to uniquely determine all angles.", 1) < 0)
			    throw py::error_already_set();
		    return out;
	    }, py::arg("seq"), py::arg("degrees") = false, py::kw_only(), py::arg("suppress_warnings") = false)
	    .def("apply", &apply, py::arg("vectors"), py::arg("inverse") = false, "Rotates vectors, (3,) or (N, 3).")
	    .def("inv", [](const Rotation& r) {
		    Rotation out = r;
		    for (Quat& q : out.quats) q = inverse(q);
		    return out;
	    })
	    .def("magnitude", [](const Rotation& r) -> py::object {
		    if (r.single) return py::float_(magnitudeOf(r.quats[0]));
		    py::array_t<double> out(py::ssize_t(r.quats.size()));
		    for (size_t i = 0; i < r.quats.size(); ++i) out.mutable_data()[i] = magnitudeOf(r.quats[i]);
		    return std::move(out);
	    }, "Rotation angles, radians in [0, pi].")
	    .def("mean", &mean, py::arg("weights") = py::none(), "The (weighted) mean rotation: the chordal L2 mean of the quaternions.")
	    // p * q applies q first, then p. Either may be a scipy Rotation (scipy's __mul__ returns NotImplemented for ours,
	    // so scipy * ours lands in __rmul__); the result is ours.
	    .def("__mul__", [](const Rotation& p, const py::object& other) -> py::object {
		    Rotation q;
		    if (!asRotation(other, q)) return py::reinterpret_borrow<py::object>(Py_NotImplemented);
		    return py::cast(multiply(p, q));
	    }, py::is_operator())
	    .def("__rmul__", [](const Rotation& q, const py::object& other) -> py::object {
		    Rotation p;
		    if (!asRotation(other, p)) return py::reinterpret_borrow<py::object>(Py_NotImplemented);
		    return py::cast(multiply(p, q));
	    }, py::is_operator())
	    .def("__getitem__", &getItem)
	    .def("__len__", [](const Rotation& r) {
		    if (r.single) throw py::type_error("Single rotation has no len");
		    return r.quats.size();
	    })
	    .def("__bool__", [](const Rotation&) { return true; })
	    .def_property_readonly("single", [](const Rotation& r) { return r.single; })
	    .def("__repr__", [](py::object self) {
		    return "metamorphysics.Rotation.from_quat(" + py::repr(self.attr("as_quat")()).cast<std::string>() + ")";
	    })
	    .def(py::pickle(
	        [](py::object self) { return py::make_tuple(self.attr("as_quat")(), self.attr("single")); },
	        [](py::tuple t) {
		        if (t.size() != 2) throw std::runtime_error("Invalid Rotation state");
		        Rotation r = fromQuat(t[0].cast<In>(), false);
		        r.single = t[1].cast<bool>();
		        return r;
	        }));

	py::class_<Slerp>(m, "Slerp", py::module_local(), "Spherical linear interpolation of rotations at increasing times (scipy.spatial.transform.Slerp).")
	    .def(py::init([](const In& times, const py::object& rotations) { return makeSlerp(times, requireRotation(rotations, "`rotations`")); }),
	         py::arg("times"), py::arg("rotations"), "rotations: a stack of ours or scipy's, one per time.")
	    .def("__call__", &interpolate, py::arg("times"), "The rotation at each time: a single rotation for a scalar time.");
}
