"""torchnp - the part of PyTorch's API that torchspin's CW EPR code uses, implemented with NumPy, so that torchspin
(https://github.com/follmerlab/torchspin) runs unchanged in the browser through Pyodide, where PyTorch is not
available.

``import torchnp`` registers the module as ``torch`` (and ``torch.linalg``, ``torch.fft``, ``torch.special``,
``torch.autograd``, ``torch.cuda``, ``torch.utils.data``, ``torch.nn``) in ``sys.modules``. Tensors are a subclass of
``numpy.ndarray`` with torch's methods added; where a method name means something else in NumPy (``sum(dim=...)``,
``max(dim)`` returning values and indices, ``repeat``, ``view``, ``transpose(a, b)``, ``squeeze``, ``size()``,
``nonzero``, ``sort``, ...), calls made from inside NumPy or SciPy (or with NumPy's ``axis`` keyword) keep the NumPy
meaning, and every other call gets torch's. There is no autograd: ``requires_grad`` is always False, ``no_grad`` does
nothing, and asking for a gradient raises. Everything runs in float64/complex128 on the "cpu".
"""
import builtins
import collections
import math
import sys
import types

import numpy as np

_pymax, _pymin, _pyabs, _pyall, _pyany, _pysum = builtins.max, builtins.min, builtins.abs, builtins.all, builtins.any, builtins.sum
__version__ = "2.6.0+numpy"

# ---------------------------------------------------------------- dtypes and devices
float16 = half = np.dtype("float16")
float32 = float = np.dtype("float32")
float64 = double = np.dtype("float64")
complex64 = cfloat = np.dtype("complex64")
complex128 = cdouble = np.dtype("complex128")
int8 = np.dtype("int8")
uint8 = np.dtype("uint8")
int16 = short = np.dtype("int16")
int32 = int = np.dtype("int32")
int64 = long = np.dtype("int64")
bool = np.dtype("bool")
dtype = np.dtype
_DEFAULT = [float64]


def get_default_dtype():
    return _DEFAULT[0]


def set_default_dtype(d):
    _DEFAULT[0] = np.dtype(d)


def _dt(d):
    if d is None:
        return None
    if isinstance(d, str):
        return np.dtype({"float": "float32", "double": "float64", "long": "int64", "int": "int32", "cfloat": "complex64",
                         "cdouble": "complex128", "bool": "bool"}.get(d, d))
    return np.dtype(d)


def is_complex(x):
    return np.iscomplexobj(x)


def is_floating_point(x):
    return np.issubdtype(np.asarray(x).dtype, np.floating)


class device:
    def __init__(self, kind="cpu", index=None):
        kind = str(kind.type if isinstance(kind, device) else kind)
        self.type = kind.split(":")[0]
        self.index = index

    def __repr__(self):
        return f"device(type='{self.type}')"

    def __str__(self):
        return self.type

    def __eq__(self, other):
        return str(other).split(":")[0] == self.type

    def __hash__(self):
        return hash(self.type)


_CPU = device("cpu")


class finfo:
    def __init__(self, d=None):
        f = np.finfo(_dt(d) if d is not None else float64)
        self.eps, self.max, self.min, self.tiny, self.resolution = (builtins.float(f.eps), builtins.float(f.max),
                                                                    builtins.float(f.min), builtins.float(f.tiny),
                                                                    builtins.float(f.resolution))
        self.smallest_normal = self.tiny
        self.bits = f.bits


class iinfo:
    def __init__(self, d):
        f = np.iinfo(_dt(d))
        self.max, self.min, self.bits = builtins.int(f.max), builtins.int(f.min), f.bits


class Size(tuple):
    def __getitem__(self, k):
        r = tuple.__getitem__(self, k)
        return Size(r) if isinstance(k, slice) else r

    def __add__(self, other):
        return Size(tuple.__add__(self, tuple(other)))

    def __radd__(self, other):
        return Size(tuple(other) + tuple(self))

    def numel(self):
        return builtins.int(np.prod(self)) if len(self) else 1


# ---------------------------------------------------------------- telling NumPy's calls from torch-style ones
def _from_numpy(depth=2):
    """True when the method was called from inside NumPy or SciPy (which expect NumPy's meaning)."""
    f = sys._getframe(depth)
    name = f.f_globals.get("__name__", "")
    return name.startswith(("numpy", "scipy"))


def _axis(dim):
    if dim is None:
        return None
    if isinstance(dim, (list, tuple)):
        return tuple(builtins.int(d) for d in dim)
    return builtins.int(dim)


def _shape(args):
    if len(args) == 1 and isinstance(args[0], (tuple, list, Size, np.ndarray)):
        return tuple(builtins.int(s) for s in args[0])
    return tuple(builtins.int(s) for s in args)


def _t(a):
    """A Tensor view of a (scalars become 0-d tensors)."""
    if isinstance(a, Tensor):
        return a
    return np.asarray(a).view(Tensor)


_ValIdx = collections.namedtuple("return_types", ["values", "indices"])


class Tensor(np.ndarray):
    """A NumPy array with torch's methods. Hashable by identity, as torch tensors are."""

    __hash__ = object.__hash__

    def __new__(cls, *args):
        if len(args) == 1 and not isinstance(args[0], (builtins.int, np.integer)):
            return np.asarray(args[0], dtype=float32).view(cls)
        return np.zeros(_shape(args), dtype=float32).view(cls)

    def __array_wrap__(self, arr, context=None, return_scalar=False):
        # keep 0-d results (sums, maxima, ...) as tensors, as torch does
        return np.ndarray.__array_wrap__(self, arr, context, False)

    def __getitem__(self, key):
        if isinstance(key, Tensor):
            key = key.view(np.ndarray)
        elif isinstance(key, tuple):
            key = tuple(k.view(np.ndarray) if isinstance(k, Tensor) else k for k in key)
        r = np.ndarray.__getitem__(self, key)
        if not isinstance(r, np.ndarray):
            return np.asarray(r).view(Tensor)
        return r

    def __setitem__(self, key, value):
        if isinstance(key, Tensor):
            key = key.view(np.ndarray)
        elif isinstance(key, tuple):
            key = tuple(k.view(np.ndarray) if isinstance(k, Tensor) else k for k in key)
        np.ndarray.__setitem__(self, key, value)

    def __bool__(self):
        return builtins.bool(np.ndarray.__bool__(self))

    def __repr__(self):
        return "tensor(" + np.array2string(self.view(np.ndarray), separator=", ") + ")"

    # ---- attributes torch has
    requires_grad = False
    grad = None
    grad_fn = None
    is_leaf = True
    is_cuda = False
    is_sparse = False

    @property
    def device(self):
        return _CPU

    @property
    def size(self):
        return _SizeAttr(self)

    @property
    def shape(self):
        return Size(np.ndarray.shape.__get__(self))

    @shape.setter
    def shape(self, value):
        np.ndarray.shape.__set__(self, value)

    @property
    def mT(self):
        return np.swapaxes(self, -1, -2)

    @property
    def mH(self):
        return np.swapaxes(self, -1, -2).conj()

    @property
    def H(self):
        return self.T.conj()

    @property
    def data(self):
        if _from_numpy():
            return np.ndarray.data.__get__(self)
        return self

    # ---- conversions
    # torch converts any one-element tensor to a Python number (NumPy 2.5 refuses arrays that are not 0-dimensional)
    def __float__(self):
        return builtins.float(self.view(np.ndarray).reshape(-1)[0]) if self.size == 1 else np.ndarray.__float__(self)

    def __int__(self):
        return builtins.int(self.view(np.ndarray).reshape(-1)[0]) if self.size == 1 else np.ndarray.__int__(self)

    def numpy(self, force=False):
        return self.view(np.ndarray)

    def detach(self):
        return self

    def clone(self, memory_format=None):
        return np.ndarray.copy(self)

    def cpu(self):
        return self

    def cuda(self, *a, **k):
        return self

    def contiguous(self, memory_format=None):
        return np.ascontiguousarray(self).view(Tensor)

    def is_contiguous(self, memory_format=None):
        return self.flags["C_CONTIGUOUS"]

    def requires_grad_(self, flag=True):
        return self

    def retain_grad(self):
        return self

    def to(self, *args, **kw):
        d = kw.get("dtype")
        for a in args:
            if isinstance(a, np.dtype) or (isinstance(a, type) and issubclass(a, np.generic)):
                d = a
            elif isinstance(a, Tensor):
                d = a.dtype
        if d is not None and np.dtype(d) != self.dtype:
            out = self.astype(d)
            if np.iscomplexobj(self) and not np.issubdtype(np.dtype(d), np.complexfloating):
                out = np.real(self).astype(d)
            return out.view(Tensor)
        return self.copy() if kw.get("copy") else self

    def type(self, d=None):
        if d is None:
            return "torch." + {"float64": "DoubleTensor", "float32": "FloatTensor", "int64": "LongTensor"}.get(
                str(self.dtype), "Tensor")
        return self.to(_dt(d))

    def type_as(self, other):
        return self.to(other.dtype)

    def double(self):
        return self.to(float64)

    def float(self):
        return self.to(float32)

    def half(self):
        return self.to(float16)

    def long(self):
        return self.to(int64)

    def int(self):
        return self.to(int32)

    def bool(self):
        return self.to(bool)

    def cdouble(self):
        return self.to(complex128)

    def cfloat(self):
        return self.to(complex64)

    def numel(self):
        return builtins.int(np.ndarray.size.__get__(self))

    def nelement(self):
        return self.numel()

    def dim(self):
        return self.ndim

    def ndimension(self):
        return self.ndim

    def element_size(self):
        return self.itemsize

    def is_complex(self):
        return np.iscomplexobj(self)

    def is_floating_point(self):
        return np.issubdtype(self.dtype, np.floating)

    def tolist(self):
        return np.ndarray.tolist(self)

    def item(self, *a):
        return np.ndarray.item(self, *a)

    def new_zeros(self, *size, dtype=None, device=None, requires_grad=False):
        return zeros(_shape(size), dtype=dtype or self.dtype)

    def new_ones(self, *size, dtype=None, device=None, requires_grad=False):
        return ones(_shape(size), dtype=dtype or self.dtype)

    def new_full(self, size, value, dtype=None, device=None, requires_grad=False):
        return full(size, value, dtype=dtype or self.dtype)

    def new_empty(self, *size, dtype=None, device=None, requires_grad=False):
        return zeros(_shape(size), dtype=dtype or self.dtype)

    def new_tensor(self, data, dtype=None, device=None, requires_grad=False):
        return tensor(data, dtype=dtype or self.dtype)

    # ---- shapes
    def view(self, *args, **kw):
        if kw or _from_numpy() or (len(args) == 1 and (isinstance(args[0], (type, np.dtype)) or args[0] is None)):
            return np.ndarray.view(self, *args, **kw)
        return np.reshape(self, _shape(args))

    def view_as(self, other):
        return np.reshape(self, other.shape)

    def reshape(self, *args, **kw):
        if kw or _from_numpy():
            return np.ndarray.reshape(self, *args, **kw)
        return np.reshape(self, _shape(args))

    def reshape_as(self, other):
        return np.reshape(self, other.shape)

    def unsqueeze(self, dim):
        return np.expand_dims(self, builtins.int(dim))

    def unsqueeze_(self, dim):
        return self.unsqueeze(dim)

    def squeeze(self, *args, **kw):
        if "axis" in kw or _from_numpy():
            return np.ndarray.squeeze(self, *args, **kw)
        dim = args[0] if args else kw.get("dim")
        if dim is None:
            return np.ndarray.squeeze(self)
        dims = dim if isinstance(dim, (tuple, list)) else (dim,)
        dims = tuple(d % self.ndim for d in dims if self.ndim and self.shape[d] == 1)
        return np.ndarray.squeeze(self, axis=dims) if dims else self

    def flatten(self, *args, **kw):
        if "order" in kw or _from_numpy() or (args and isinstance(args[0], str)):
            return np.ndarray.flatten(self, *args, **kw)
        start = builtins.int(args[0] if args else kw.get("start_dim", 0))
        end = builtins.int(args[1] if len(args) > 1 else kw.get("end_dim", -1))
        if self.ndim == 0:
            return np.reshape(self, (1,))
        start %= self.ndim
        end %= self.ndim
        shp = self.shape[:start] + (-1,) + self.shape[end + 1:]
        return np.reshape(self, shp)

    def permute(self, *dims):
        return np.transpose(self, _shape(dims))

    def transpose(self, *args, **kw):
        if kw or _from_numpy() or len(args) != 2:
            return np.ndarray.transpose(self, *args, **kw)
        return np.swapaxes(self, builtins.int(args[0]), builtins.int(args[1]))

    def t(self):
        return self.T

    def movedim(self, src, dst):
        return np.moveaxis(self, src, dst)

    def expand(self, *sizes):
        sizes = _shape(sizes)
        lead = len(sizes) - self.ndim
        shape = tuple(self.shape[i - lead] if s == -1 else s for i, s in enumerate(sizes))
        return np.broadcast_to(self, shape).view(Tensor)

    def expand_as(self, other):
        return np.broadcast_to(self, other.shape).view(Tensor)

    def repeat(self, *args, **kw):
        if "axis" in kw or _from_numpy():
            return np.ndarray.repeat(self, *args, **kw)
        reps = _shape(args)
        a = self.reshape((1,) * (len(reps) - self.ndim) + self.shape) if len(reps) > self.ndim else self
        return np.tile(a, reps).view(Tensor)

    def repeat_interleave(self, repeats, dim=None, output_size=None):
        return repeat_interleave(self, repeats, dim)

    def flip(self, *dims):
        return np.flip(self, _axis(_shape(dims)))

    def roll(self, shifts, dims=None):
        return np.roll(self, shifts, dims)

    def narrow(self, dim, start, length):
        idx = [slice(None)] * self.ndim
        idx[dim] = slice(builtins.int(start), builtins.int(start) + builtins.int(length))
        return self[tuple(idx)]

    def unbind(self, dim=0):
        return tuple(np.moveaxis(self, dim, 0))

    def chunk(self, n, dim=0):
        return chunk(self, n, dim)

    def split(self, size, dim=0):
        return split(self, size, dim)

    def unfold(self, dim, size, step):
        v = np.lib.stride_tricks.sliding_window_view(self, size, axis=dim)
        idx = [slice(None)] * v.ndim
        idx[dim] = slice(None, None, step)
        return v[tuple(idx)].view(Tensor)

    def index_select(self, dim, index):
        return np.take(self, np.asarray(index), axis=dim)

    def gather(self, dim, index):
        return np.take_along_axis(self, np.asarray(index), axis=dim)

    def masked_fill(self, mask, value):
        out = self.copy()
        out[np.broadcast_to(np.asarray(mask), self.shape)] = value
        return out

    def masked_fill_(self, mask, value):
        self[np.broadcast_to(np.asarray(mask), self.shape)] = value
        return self

    def index_add(self, dim, index, source, alpha=1):
        out = self.copy()
        return out.index_add_(dim, index, source, alpha=alpha)

    def index_add_(self, dim, index, source, alpha=1):
        src = np.asarray(source) * alpha
        target = np.moveaxis(self, dim, 0)
        np.add.at(target, np.asarray(index), np.moveaxis(src, dim, 0) if src.ndim else src)
        return self

    def scatter_add_(self, dim, index, src):
        index = np.asarray(index)
        src = np.asarray(src)
        idx = list(np.indices(index.shape, sparse=True))
        idx[dim] = index
        np.add.at(self, tuple(idx), src[tuple(slice(0, s) for s in index.shape)])
        return self

    def scatter_reduce_(self, dim, index, src, reduce, include_self=True):
        index = np.asarray(index)
        src = np.asarray(src)[tuple(slice(0, s) for s in index.shape)]
        idx = list(np.indices(index.shape, sparse=True))
        idx[dim] = index
        idx = tuple(idx)
        if reduce in ("sum", "mean"):
            if not include_self:
                self[idx] = 0
            np.add.at(self, idx, src)
            if reduce == "mean":
                cnt = np.zeros(self.shape)
                np.add.at(cnt, idx, 1)
                self[...] = self / np.maximum(cnt + (1 if include_self else 0), 1)
        else:
            ufunc = {"amax": np.maximum, "amin": np.minimum, "prod": np.multiply}[reduce]
            if not include_self:
                self[idx] = {"amax": -np.inf, "amin": np.inf, "prod": 1}[reduce]
            ufunc.at(self, idx, src)
        return self

    def scatter_reduce(self, dim, index, src, reduce, include_self=True):
        return self.copy().scatter_reduce_(dim, index, src, reduce, include_self=include_self)

    def scatter_add(self, dim, index, src):
        return self.copy().scatter_add_(dim, index, src)

    def scatter_(self, dim, index, src):
        index = np.asarray(index)
        idx = list(np.indices(index.shape, sparse=True))
        idx[dim] = index
        self[tuple(idx)] = src if np.ndim(src) == 0 else np.asarray(src)[tuple(slice(0, s) for s in index.shape)]
        return self

    def index_put_(self, indices, values, accumulate=False):
        indices = tuple(np.asarray(i) for i in indices)
        if accumulate:
            np.add.at(self, indices, np.asarray(values))
        else:
            self[indices] = values
        return self

    def index_put(self, indices, values, accumulate=False):
        return self.copy().index_put_(indices, values, accumulate)

    def index_fill_(self, dim, index, value):
        idx = [slice(None)] * self.ndim
        idx[dim] = np.asarray(index)
        self[tuple(idx)] = value
        return self

    def diagonal(self, offset=0, dim1=0, dim2=1, **kw):
        if kw:
            return np.ndarray.diagonal(self, offset, kw.get("axis1", dim1), kw.get("axis2", dim2))
        return np.diagonal(self, offset, dim1, dim2).view(Tensor)

    def diag(self, diagonal=0):
        return np.diag(self, diagonal).view(Tensor)

    def diag_embed(self, offset=0, dim1=-2, dim2=-1):
        return diag_embed(self, offset, dim1, dim2)

    def tril(self, diagonal=0):
        return np.tril(self, diagonal)

    def triu(self, diagonal=0):
        return np.triu(self, diagonal)

    def fill_diagonal_(self, value, wrap=False):
        np.fill_diagonal(self, value, wrap)
        return self

    # ---- reductions (torch's dim / keepdim; max/min/sort with dim give values and indices)
    def _red(self, name, args, kw, torch_fn):
        if "axis" in kw or "out" in kw or _from_numpy(3):
            return getattr(np.ndarray, name)(self, *args, **kw)
        return torch_fn(self, *args, **kw)

    def sum(self, *a, **k):
        return self._red("sum", a, k, sum)

    def mean(self, *a, **k):
        return self._red("mean", a, k, mean)

    def prod(self, *a, **k):
        return self._red("prod", a, k, prod)

    def any(self, *a, **k):
        return self._red("any", a, k, any)

    def all(self, *a, **k):
        return self._red("all", a, k, all)

    def std(self, *a, **k):
        return self._red("std", a, k, std)

    def var(self, *a, **k):
        return self._red("var", a, k, var)

    def max(self, *a, **k):
        return self._red("max", a, k, max)

    def min(self, *a, **k):
        return self._red("min", a, k, min)

    def cumsum(self, *a, **k):
        return self._red("cumsum", a, k, cumsum)

    def cumprod(self, *a, **k):
        return self._red("cumprod", a, k, cumprod)

    def argmax(self, *a, **k):
        return self._red("argmax", a, k, argmax)

    def argmin(self, *a, **k):
        return self._red("argmin", a, k, argmin)

    def sort(self, *a, **k):
        if "axis" in k or "kind" in k or "order" in k or _from_numpy():
            return np.ndarray.sort(self, *a, **k)
        return sort(self, *a, **k)

    def argsort(self, *a, **k):
        if "axis" in k or "kind" in k or "order" in k or _from_numpy():
            return np.ndarray.argsort(self, *a, **k)
        return argsort(self, *a, **k)

    def nonzero(self, *a, **k):
        if _from_numpy():
            return np.ndarray.nonzero(self)
        return nonzero(self, **k)

    def amax(self, dim=None, keepdim=False):
        return amax(self, dim, keepdim)

    def amin(self, dim=None, keepdim=False):
        return amin(self, dim, keepdim)

    def norm(self, p="fro", dim=None, keepdim=False, dtype=None):
        return norm(self, p, dim, keepdim)

    def count_nonzero(self, dim=None):
        return _t(np.count_nonzero(self, axis=_axis(dim)))

    def logsumexp(self, dim, keepdim=False):
        return logsumexp(self, dim, keepdim)

    def unique(self, **kw):
        return unique(self, **kw)

    def trace(self, *a, **k):
        if a or k or _from_numpy():
            return np.ndarray.trace(self, *a, **k)
        return _t(np.trace(self))

    def dot(self, other, *a):
        if a or _from_numpy():
            return np.ndarray.dot(self, other, *a)
        return _t(np.dot(self, other))

    # ---- elementwise
    def abs(self):
        return np.abs(self)

    def abs_(self):
        np.abs(self, out=self)
        return self

    def sqrt(self):
        return np.sqrt(self)

    def rsqrt(self):
        return 1.0 / np.sqrt(self)

    def exp(self):
        return np.exp(self)

    def log(self):
        return np.log(self)

    def log10(self):
        return np.log10(self)

    def log1p(self):
        return np.log1p(self)

    def expm1(self):
        return np.expm1(self)

    def sin(self):
        return np.sin(self)

    def cos(self):
        return np.cos(self)

    def tan(self):
        return np.tan(self)

    def arccos(self):
        return np.arccos(self)

    def acos(self):
        return np.arccos(self)

    def asin(self):
        return np.arcsin(self)

    def atan(self):
        return np.arctan(self)

    def atan2(self, o):
        return np.arctan2(self, o)

    def sinh(self):
        return np.sinh(self)

    def cosh(self):
        return np.cosh(self)

    def tanh(self):
        return np.tanh(self)

    def sigmoid(self):
        return 1.0 / (1.0 + np.exp(-self))

    def square(self):
        return np.square(self)

    def pow(self, e):
        return np.power(self, e)

    def reciprocal(self):
        return 1.0 / self

    def neg(self):
        return -self

    def sign(self):
        return np.sign(self)

    def floor(self):
        return np.floor(self)

    def ceil(self):
        return np.ceil(self)

    def trunc(self):
        return np.trunc(self)

    def frac(self):
        return self - np.trunc(self)

    def round(self, *a, decimals=0, **k):
        if a or k or _from_numpy():
            return np.ndarray.round(self, *a, **k) if a or k else np.ndarray.round(self, decimals)
        return np.round(self, decimals)

    def angle(self):
        return np.angle(self)

    def conj_physical(self):
        return np.conj(self)

    def resolve_conj(self):
        return self

    def isnan(self):
        return np.isnan(self)

    def isinf(self):
        return np.isinf(self)

    def isfinite(self):
        return np.isfinite(self)

    def clamp(self, min=None, max=None):
        return clamp(self, min, max)

    def clip(self, *a, **k):
        if "out" in k or _from_numpy():
            return np.ndarray.clip(self, *a, **k)
        return clamp(self, *a, **k)

    def clamp_(self, min=None, max=None):
        self[...] = clamp(self, min, max)
        return self

    def clamp_min(self, v):
        return np.maximum(self, v)

    def clamp_max(self, v):
        return np.minimum(self, v)

    def clamp_min_(self, v):
        np.maximum(self, v, out=self)
        return self

    def nan_to_num(self, nan=0.0, posinf=None, neginf=None):
        return np.nan_to_num(self, nan=nan, posinf=posinf, neginf=neginf)

    def maximum(self, o):
        return np.maximum(self, o)

    def minimum(self, o):
        return np.minimum(self, o)

    def where(self, cond, other):
        return where(cond, self, other)

    def outer(self, o):
        return np.outer(self, o).view(Tensor)

    def matmul(self, o):
        return np.matmul(self, o)

    def mm(self, o):
        return np.matmul(self, o)

    def bmm(self, o):
        return np.matmul(self, o)

    def mv(self, o):
        return np.matmul(self, o)

    def kron(self, o):
        return np.kron(self, o).view(Tensor)

    def cross(self, o, dim=-1):
        return np.cross(self, o, axis=dim).view(Tensor)

    def diff(self, n=1, dim=-1, prepend=None, append=None):
        return diff(self, n, dim, prepend, append)

    def eq(self, o):
        return self == o

    def ne(self, o):
        return self != o

    def lt(self, o):
        return self < o

    def le(self, o):
        return self <= o

    def gt(self, o):
        return self > o

    def ge(self, o):
        return self >= o

    def logical_and(self, o):
        return np.logical_and(self, o)

    def logical_or(self, o):
        return np.logical_or(self, o)

    def logical_not(self):
        return np.logical_not(self)

    def add(self, o, alpha=1):
        return self + o * alpha

    def sub(self, o, alpha=1):
        return self - o * alpha

    def mul(self, o):
        return self * o

    def div(self, o, rounding_mode=None):
        r = np.true_divide(self, o)
        if rounding_mode == "floor":
            r = np.floor(r)
        elif rounding_mode == "trunc":
            r = np.trunc(r)
        return r

    def add_(self, o, alpha=1):
        self[...] = self + o * alpha
        return self

    def sub_(self, o, alpha=1):
        self[...] = self - o * alpha
        return self

    def mul_(self, o):
        self[...] = self * o
        return self

    def div_(self, o):
        self[...] = self / o
        return self

    def pow_(self, e):
        self[...] = self ** e
        return self

    def copy_(self, src, non_blocking=False):
        self[...] = np.asarray(src)
        return self

    def zero_(self):
        self[...] = 0
        return self

    def fill_(self, v):
        self[...] = v
        return self

    def normal_(self, mean=0.0, std=1.0, generator=None):
        self[...] = _rng(generator).normal(mean, std, self.shape)
        return self

    def uniform_(self, a=0.0, b=1.0, generator=None):
        self[...] = _rng(generator).uniform(a, b, self.shape)
        return self

    def to_sparse(self):
        return self

    def to_dense(self):
        return self

    def backward(self, *a, **k):
        raise RuntimeError("no gradients in the browser (torchnp has no autograd)")

    def register_hook(self, fn):
        return None


class _SizeAttr(builtins.int):
    """t.size is NumPy's element count (an int) and torch's size() / size(d) at the same time."""

    def __new__(cls, t):
        obj = builtins.int.__new__(cls, np.ndarray.size.__get__(t))
        obj._shape = t.shape
        return obj

    def __call__(self, d=None):
        if d is None:
            return Size(self._shape)
        return self._shape[d]


Parameter = Tensor


# ---------------------------------------------------------------- creation
def tensor(data, dtype=None, device=None, requires_grad=False, pin_memory=False):
    if isinstance(data, (list, tuple)) and data and _pyany(isinstance(d, np.ndarray) for d in data):
        data = [np.asarray(d) for d in data]
    return np.array(data, dtype=_dt(dtype)).view(Tensor)


def as_tensor(data, dtype=None, device=None):
    if isinstance(data, Tensor) and (dtype is None or np.dtype(dtype) == data.dtype):
        return data
    if isinstance(data, (list, tuple)) and data and _pyany(isinstance(d, np.ndarray) for d in data):
        data = [np.asarray(d) for d in data]
    a = np.asarray(data, dtype=_dt(dtype))
    return a.view(Tensor)


asarray = as_tensor


def from_numpy(a):
    return np.asarray(a).view(Tensor)


def is_tensor(x):
    return isinstance(x, Tensor)


def numel(x):
    return np.size(x)


def _mk(fn, size, dtype, fill=None):
    shape = _shape(size)
    d = _dt(dtype) or _DEFAULT[0]
    return (fn(shape, dtype=d) if fill is None else np.full(shape, fill, dtype=d)).view(Tensor)


def zeros(*size, dtype=None, device=None, requires_grad=False, out=None, layout=None):
    return _mk(np.zeros, size, dtype)


def ones(*size, dtype=None, device=None, requires_grad=False, out=None, layout=None):
    return _mk(np.ones, size, dtype)


def empty(*size, dtype=None, device=None, requires_grad=False, out=None, layout=None):
    return _mk(np.zeros, size, dtype)


def full(size, fill_value, dtype=None, device=None, requires_grad=False):
    if dtype is None:
        dtype = (np.bool_ if isinstance(fill_value, builtins.bool) else np.int64 if isinstance(fill_value, builtins.int)
                 else np.complex128 if isinstance(fill_value, builtins.complex) else _DEFAULT[0])
    return np.full(_shape([size] if isinstance(size, (builtins.int, np.integer)) else [size]), fill_value,
                   dtype=_dt(dtype)).view(Tensor)


def _like(fn, x, dtype):
    return fn(np.shape(x), dtype=_dt(dtype) or np.asarray(x).dtype).view(Tensor)


def zeros_like(x, dtype=None, device=None, requires_grad=False, memory_format=None):
    return _like(np.zeros, x, dtype)


def ones_like(x, dtype=None, device=None, requires_grad=False, memory_format=None):
    return _like(np.ones, x, dtype)


def empty_like(x, dtype=None, device=None, requires_grad=False, memory_format=None):
    return _like(np.zeros, x, dtype)


def full_like(x, v, dtype=None, device=None, requires_grad=False, memory_format=None):
    return np.full(np.shape(x), v, dtype=_dt(dtype) or np.asarray(x).dtype).view(Tensor)


def rand_like(x, dtype=None, device=None, generator=None):
    return _t(_rng(generator).random(np.shape(x)))


def randn_like(x, dtype=None, device=None, generator=None):
    return _t(_rng(generator).standard_normal(np.shape(x)))


def eye(n, m=None, dtype=None, device=None, requires_grad=False):
    return np.eye(builtins.int(n), None if m is None else builtins.int(m), dtype=_dt(dtype) or _DEFAULT[0]).view(Tensor)


def arange(start, end=None, step=1, dtype=None, device=None, requires_grad=False):
    if end is None:
        start, end = 0, start
    vals = [np.asarray(v).item() if isinstance(v, np.ndarray) else v for v in (start, end, step)]
    if dtype is None:
        dtype = np.int64 if _pyall(isinstance(v, (builtins.int, np.integer)) for v in vals) else _DEFAULT[0]
    return np.arange(*vals, dtype=_dt(dtype)).view(Tensor)


def linspace(start, end, steps, dtype=None, device=None, requires_grad=False):
    return np.linspace(np.asarray(start).item(), np.asarray(end).item(), builtins.int(steps),
                       dtype=_dt(dtype) or _DEFAULT[0]).view(Tensor)


def logspace(start, end, steps, base=10.0, dtype=None, device=None):
    return np.logspace(start, end, builtins.int(steps), base=base, dtype=_dt(dtype) or _DEFAULT[0]).view(Tensor)


def complex(real, imag):
    return (np.asarray(real) + 1j * np.asarray(imag)).view(Tensor)


def polar(absval, angle):
    return (np.asarray(absval) * np.exp(1j * np.asarray(angle))).view(Tensor)


def view_as_real(x):
    x = np.asarray(x)
    return np.stack([x.real, x.imag], -1).view(Tensor)


def view_as_complex(x):
    x = np.asarray(x)
    return (x[..., 0] + 1j * x[..., 1]).view(Tensor)


# ---------------------------------------------------------------- random numbers
class Generator:
    def __init__(self, device="cpu"):
        self._rng = np.random.default_rng()

    def manual_seed(self, seed):
        self._rng = np.random.default_rng(builtins.int(seed))
        return self

    def seed(self):
        s = np.random.SeedSequence().entropy % (2 ** 63)
        self._rng = np.random.default_rng(s)
        return s

    def initial_seed(self):
        return 0


_GLOBAL = Generator()


def manual_seed(seed):
    _GLOBAL.manual_seed(seed)
    return _GLOBAL


def _rng(generator=None):
    return (generator or _GLOBAL)._rng


def rand(*size, generator=None, dtype=None, device=None, requires_grad=False):
    return _t(_rng(generator).random(_shape(size)).astype(_dt(dtype) or _DEFAULT[0]))


def randn(*size, generator=None, dtype=None, device=None, requires_grad=False):
    return _t(_rng(generator).standard_normal(_shape(size)).astype(_dt(dtype) or _DEFAULT[0]))


def randint(low, high=None, size=None, generator=None, dtype=None, device=None):
    if high is None:
        low, high = 0, low
    return _t(_rng(generator).integers(low, high, _shape(size)))


def randperm(n, generator=None, dtype=None, device=None):
    return _t(_rng(generator).permutation(builtins.int(n)))


def normal(mean, std, size=None, generator=None):
    return _t(_rng(generator).normal(mean, std, size if size is None else _shape(size)))


def multinomial(probs, num_samples, replacement=False, generator=None):
    p = np.asarray(probs, float)
    p = p / p.sum()
    return _t(_rng(generator).choice(p.size, num_samples, replace=replacement, p=p))


# ---------------------------------------------------------------- joining, splitting, indexing
def cat(tensors, dim=0, out=None):
    return np.concatenate([np.asarray(t) for t in tensors], axis=dim).view(Tensor)


concat = concatenate = cat


def stack(tensors, dim=0, out=None):
    return np.stack([np.asarray(t) for t in tensors], axis=dim).view(Tensor)


def hstack(tensors):
    return np.hstack([np.asarray(t) for t in tensors]).view(Tensor)


def vstack(tensors):
    return np.vstack([np.asarray(t) for t in tensors]).view(Tensor)


def column_stack(tensors):
    return np.column_stack([np.asarray(t) for t in tensors]).view(Tensor)


def split(x, size, dim=0):
    n = np.shape(x)[dim]
    if isinstance(size, (builtins.int, np.integer)):
        cuts = list(range(builtins.int(size), n, builtins.int(size)))
    else:
        cuts = list(np.cumsum(size)[:-1])
    return tuple(p.view(Tensor) for p in np.split(np.asarray(x), cuts, axis=dim))


def chunk(x, n, dim=0):
    size = -(-np.shape(x)[dim] // builtins.int(n))
    return split(x, size, dim)


def tensor_split(x, sections, dim=0):
    return tuple(p.view(Tensor) for p in np.array_split(np.asarray(x), sections, axis=dim))


def unbind(x, dim=0):
    return tuple(np.moveaxis(_t(x), dim, 0))


def flip(x, dims):
    return np.flip(_t(x), _axis(dims))


def roll(x, shifts, dims=None):
    return np.roll(_t(x), shifts, dims)


def squeeze(x, dim=None):
    return _t(x).squeeze(dim) if dim is not None else np.squeeze(_t(x))


def unsqueeze(x, dim):
    return np.expand_dims(_t(x), builtins.int(dim))


def reshape(x, shape):
    return np.reshape(_t(x), _shape([shape]))


def flatten(x, start_dim=0, end_dim=-1):
    return _t(x).flatten(start_dim, end_dim)


def permute(x, dims):
    return np.transpose(_t(x), _shape([dims]))


def transpose(x, a, b):
    return np.swapaxes(_t(x), a, b)


swapaxes = swapdims = transpose


def movedim(x, src, dst):
    return np.moveaxis(_t(x), src, dst)


def broadcast_to(x, shape):
    return np.broadcast_to(_t(x), _shape([shape])).view(Tensor)


def broadcast_tensors(*xs):
    return tuple(b.view(Tensor) for b in np.broadcast_arrays(*[np.asarray(x) for x in xs]))


def broadcast_shapes(*shapes):
    return Size(np.broadcast_shapes(*shapes))


def index_select(x, dim, index):
    return np.take(_t(x), np.asarray(index), axis=dim)


def gather(x, dim, index):
    return np.take_along_axis(_t(x), np.asarray(index), axis=dim)


def take_along_dim(x, indices, dim=None):
    if dim is None:
        return np.take(_t(x).ravel(), np.asarray(indices))
    return np.take_along_axis(_t(x), np.asarray(indices), axis=dim)


def masked_select(x, mask):
    return _t(np.asarray(x)[np.broadcast_to(np.asarray(mask), np.shape(x))])


def where(cond, a=None, b=None):
    if a is None and b is None:
        return tuple(_t(i) for i in np.nonzero(np.asarray(cond)))
    return np.where(np.asarray(cond), a, b).view(Tensor)


def nonzero(x, as_tuple=False):
    idx = np.nonzero(np.asarray(x))
    if as_tuple:
        return tuple(_t(i) for i in idx)
    return _t(np.stack(idx, -1) if idx else np.zeros((0, 0), np.int64))


def argwhere(x):
    return _t(np.argwhere(np.asarray(x)))


def repeat_interleave(x, repeats=None, dim=None, output_size=None):
    if repeats is None:          # torch.repeat_interleave(counts) -> indices
        return _t(np.repeat(np.arange(np.size(x)), np.asarray(x)))
    r = np.asarray(repeats)
    return _t(np.repeat(np.asarray(x), r, axis=dim))


def tile(x, reps):
    return _t(np.tile(np.asarray(x), reps))


def diag(x, diagonal=0):
    return _t(np.diag(np.asarray(x), diagonal))


def diagonal(x, offset=0, dim1=0, dim2=1):
    return _t(np.diagonal(np.asarray(x), offset, dim1, dim2))


def diag_embed(x, offset=0, dim1=-2, dim2=-1):
    x = np.asarray(x)
    n = x.shape[-1] + _pyabs(offset)
    out = np.zeros(x.shape[:-1] + (n, n), dtype=x.dtype)
    i = np.arange(x.shape[-1])
    r, c = (i, i + offset) if offset >= 0 else (i - offset, i)
    out[..., r, c] = x
    if (dim1, dim2) != (-2, -1):
        out = np.moveaxis(out, (-2, -1), (dim1, dim2))
    return _t(out)


def trace(x):
    return _t(np.trace(np.asarray(x)))


def tril(x, diagonal=0):
    return _t(np.tril(np.asarray(x), diagonal))


def triu(x, diagonal=0):
    return _t(np.triu(np.asarray(x), diagonal))


def triu_indices(row, col, offset=0, dtype=None, device=None):
    return _t(np.stack(np.triu_indices(row, offset, col)))


def tril_indices(row, col, offset=0, dtype=None, device=None):
    return _t(np.stack(np.tril_indices(row, offset, col)))


def meshgrid(*xs, indexing="ij"):
    if len(xs) == 1 and isinstance(xs[0], (list, tuple)):
        xs = xs[0]
    return tuple(_t(m) for m in np.meshgrid(*[np.asarray(x) for x in xs], indexing=indexing))


def cartesian_prod(*xs):
    grids = np.meshgrid(*[np.asarray(x) for x in xs], indexing="ij")
    out = np.stack([g.ravel() for g in grids], -1)
    return _t(out[:, 0] if len(xs) == 1 else out)


def searchsorted(sorted_sequence, values, right=False, side=None, out_int32=False, sorter=None):
    s = np.asarray(sorted_sequence)
    v = np.asarray(values)
    sd = side or ("right" if right else "left")
    if s.ndim <= 1:
        return _t(np.searchsorted(s, v, side=sd))
    flat_s = s.reshape(-1, s.shape[-1])
    flat_v = v.reshape(-1, v.shape[-1])
    out = np.stack([np.searchsorted(a, b, side=sd) for a, b in zip(flat_s, flat_v)])
    return _t(out.reshape(v.shape))


def bucketize(x, boundaries, right=False, out_int32=False):
    return _t(np.searchsorted(np.asarray(boundaries), np.asarray(x), side="right" if right else "left"))


def bincount(x, weights=None, minlength=0):
    return _t(np.bincount(np.asarray(x), None if weights is None else np.asarray(weights), minlength))


def unique(x, sorted=True, return_inverse=False, return_counts=False, dim=None):
    r = np.unique(np.asarray(x), return_inverse=return_inverse, return_counts=return_counts, axis=dim)
    if isinstance(r, tuple):
        out = [_t(r[0])]
        if return_inverse:
            out.append(_t(r[1].reshape(np.shape(x)) if dim is None else r[1]))
        if return_counts:
            out.append(_t(r[-1]))
        return tuple(out)
    return _t(r)


def unique_consecutive(x, return_inverse=False, return_counts=False, dim=None):
    a = np.asarray(x).ravel()
    if a.size == 0:
        return _t(a)
    keep = np.concatenate([[True], a[1:] != a[:-1]])
    vals = a[keep]
    out = [_t(vals)]
    if return_inverse:
        out.append(_t(np.cumsum(keep) - 1))
    if return_counts:
        idx = np.flatnonzero(keep)
        out.append(_t(np.diff(np.append(idx, a.size))))
    return out[0] if len(out) == 1 else tuple(out)


def gradient(y, spacing=1, dim=None, edge_order=1):
    y = np.asarray(y)
    if isinstance(spacing, (list, tuple)):
        spacing = [np.asarray(s) for s in spacing]
    else:
        spacing = [spacing]
    if dim is None:
        return tuple(_t(g) for g in np.atleast_1d(np.gradient(y, *spacing, edge_order=edge_order)))
    dims = dim if isinstance(dim, (list, tuple)) else [dim]
    res = np.gradient(y, *spacing, axis=tuple(dims) if len(dims) > 1 else dims[0], edge_order=edge_order)
    return tuple(_t(g) for g in (res if isinstance(res, (list, tuple)) else [res]))


def diff(x, n=1, dim=-1, prepend=None, append=None):
    kw = {}
    if prepend is not None:
        kw["prepend"] = np.asarray(prepend)
    if append is not None:
        kw["append"] = np.asarray(append)
    return _t(np.diff(np.asarray(x), n, axis=dim, **kw))


def kron(a, b):
    return _t(np.kron(np.asarray(a), np.asarray(b)))


def outer(a, b):
    return _t(np.outer(np.asarray(a), np.asarray(b)))


ger = outer


def einsum(eq, *ops):
    if len(ops) == 1 and isinstance(ops[0], (list, tuple)):
        ops = ops[0]
    return _t(np.einsum(eq, *[np.asarray(o) for o in ops], optimize=len(ops) > 2))


def matmul(a, b):
    return _t(np.matmul(np.asarray(a), np.asarray(b)))


mm = bmm = mv = matmul


def dot(a, b):
    return _t(np.dot(np.asarray(a), np.asarray(b)))


vdot = dot


def tensordot(a, b, dims=2):
    return _t(np.tensordot(np.asarray(a), np.asarray(b), dims))


def cross(a, b, dim=None):
    return _t(np.cross(np.asarray(a), np.asarray(b), axis=-1 if dim is None else dim))


def cdist(a, b, p=2.0):
    a, b = np.asarray(a), np.asarray(b)
    d = a[..., :, None, :] - b[..., None, :, :]
    return _t(np.linalg.norm(d, ord=p, axis=-1) if p != 2 else np.sqrt((d * d).sum(-1)))


# ---------------------------------------------------------------- reductions
def _kd(kw):
    return builtins.bool(kw.get("keepdim", kw.get("keepdims", False)))


def _dimarg(args, kw, key="dim"):
    if args:
        return args[0]
    return kw.get(key, kw.get("axis"))


def sum(x, *args, **kw):
    dim = _dimarg(args, kw)
    keep = args[1] if len(args) > 1 else _kd(kw)
    return _t(np.sum(np.asarray(x), axis=_axis(dim), keepdims=keep, dtype=_dt(kw.get("dtype"))))


def nansum(x, dim=None, keepdim=False, dtype=None):
    return _t(np.nansum(np.asarray(x), axis=_axis(dim), keepdims=keepdim))


def mean(x, *args, **kw):
    dim = _dimarg(args, kw)
    keep = args[1] if len(args) > 1 else _kd(kw)
    return _t(np.mean(np.asarray(x), axis=_axis(dim), keepdims=keep, dtype=_dt(kw.get("dtype"))))


def nanmean(x, dim=None, keepdim=False):
    return _t(np.nanmean(np.asarray(x), axis=_axis(dim), keepdims=keepdim))


def prod(x, *args, **kw):
    dim = _dimarg(args, kw)
    keep = args[1] if len(args) > 1 else _kd(kw)
    return _t(np.prod(np.asarray(x), axis=_axis(dim), keepdims=keep, dtype=_dt(kw.get("dtype"))))


def _ddof(args, kw):
    if "correction" in kw:
        return kw["correction"]
    unb = kw.get("unbiased", args[1] if len(args) > 1 and isinstance(args[1], builtins.bool) else True)
    return 1 if unb else 0


def std(x, *args, **kw):
    dim = args[0] if args and not isinstance(args[0], builtins.bool) else kw.get("dim")
    return _t(np.std(np.asarray(x), axis=_axis(dim), ddof=_ddof(args, kw), keepdims=_kd(kw)))


def var(x, *args, **kw):
    dim = args[0] if args and not isinstance(args[0], builtins.bool) else kw.get("dim")
    return _t(np.var(np.asarray(x), axis=_axis(dim), ddof=_ddof(args, kw), keepdims=_kd(kw)))


def any(x, *args, **kw):
    dim = _dimarg(args, kw)
    return _t(np.any(np.asarray(x), axis=_axis(dim), keepdims=args[1] if len(args) > 1 else _kd(kw)))


def all(x, *args, **kw):
    dim = _dimarg(args, kw)
    return _t(np.all(np.asarray(x), axis=_axis(dim), keepdims=args[1] if len(args) > 1 else _kd(kw)))


def _maxmin(x, args, kw, red, arg):
    x = np.asarray(x)
    if args and isinstance(args[0], np.ndarray) and not (args[0].ndim == 0 and np.issubdtype(args[0].dtype, np.integer)
                                                         and not isinstance(args[0], Tensor)):
        return _t((np.maximum if red is np.max else np.minimum)(x, args[0]))     # torch.max(a, b)
    if "other" in kw:
        return _t((np.maximum if red is np.max else np.minimum)(x, kw["other"]))
    dim = _dimarg(args, kw)
    if dim is None:
        return _t(red(x))
    keep = args[1] if len(args) > 1 else _kd(kw)
    dim = builtins.int(dim)
    vals = red(x, axis=dim, keepdims=keep)
    idx = arg(x, axis=dim)
    if keep:
        idx = np.expand_dims(idx, dim)
    return _ValIdx(_t(vals), _t(idx))


def max(x, *args, **kw):
    return _maxmin(x, args, kw, np.max, np.argmax)


def min(x, *args, **kw):
    return _maxmin(x, args, kw, np.min, np.argmin)


def amax(x, dim=None, keepdim=False):
    return _t(np.amax(np.asarray(x), axis=_axis(dim) if dim is not None and dim != () else None, keepdims=keepdim))


def amin(x, dim=None, keepdim=False):
    return _t(np.amin(np.asarray(x), axis=_axis(dim) if dim is not None and dim != () else None, keepdims=keepdim))


def aminmax(x, dim=None, keepdim=False):
    MM = collections.namedtuple("aminmax", ["min", "max"])
    return MM(amin(x, dim, keepdim), amax(x, dim, keepdim))


def argmax(x, dim=None, keepdim=False):
    x = np.asarray(x)
    if dim is None:
        return _t(np.argmax(x))
    r = np.argmax(x, axis=dim)
    return _t(np.expand_dims(r, dim) if keepdim else r)


def argmin(x, dim=None, keepdim=False):
    x = np.asarray(x)
    if dim is None:
        return _t(np.argmin(x))
    r = np.argmin(x, axis=dim)
    return _t(np.expand_dims(r, dim) if keepdim else r)


def cumsum(x, *args, **kw):
    dim = _dimarg(args, kw)
    return _t(np.cumsum(np.asarray(x), axis=dim, dtype=_dt(kw.get("dtype"))))


def cumprod(x, *args, **kw):
    dim = _dimarg(args, kw)
    return _t(np.cumprod(np.asarray(x), axis=dim, dtype=_dt(kw.get("dtype"))))


def cummax(x, dim):
    x = np.asarray(x)
    vals = np.maximum.accumulate(x, axis=dim)
    n = x.shape[dim]
    pos = np.arange(n).reshape([-1 if i == dim % x.ndim else 1 for i in range(x.ndim)])
    idx = np.maximum.accumulate(np.where(x == vals, pos, 0), axis=dim)
    return _ValIdx(_t(vals), _t(idx))


def logsumexp(x, dim, keepdim=False):
    from scipy.special import logsumexp as lse
    return _t(lse(np.asarray(x), axis=_axis(dim), keepdims=keepdim))


def sort(x, dim=-1, descending=False, stable=False):
    x = np.asarray(x)
    idx = np.argsort(-x if descending and not np.iscomplexobj(x) else x, axis=dim, kind="stable")
    if descending and np.iscomplexobj(x):
        idx = np.flip(idx, axis=dim)
    return _ValIdx(_t(np.take_along_axis(x, idx, axis=dim)), _t(idx))


def argsort(x, dim=-1, descending=False, stable=False):
    return sort(x, dim, descending, stable).indices


def topk(x, k, dim=-1, largest=True, sorted=True):
    v, i = sort(x, dim, descending=largest)
    sl = [slice(None)] * np.ndim(x)
    sl[dim] = slice(0, builtins.int(k))
    return _ValIdx(v[tuple(sl)], i[tuple(sl)])


def kthvalue(x, k, dim=-1, keepdim=False):
    v, i = sort(x, dim)
    sl = [slice(None)] * np.ndim(x)
    sl[dim] = builtins.int(k) - 1
    return _ValIdx(v[tuple(sl)], i[tuple(sl)])


def median(x, dim=None, keepdim=False):
    if dim is None:
        a = np.sort(np.asarray(x).ravel())
        return _t(a[(a.size - 1) // 2])
    v, i = sort(x, dim)
    sl = [slice(None)] * np.ndim(x)
    sl[dim] = (np.shape(x)[dim] - 1) // 2
    return _ValIdx(v[tuple(sl)], i[tuple(sl)])


def quantile(x, q, dim=None, keepdim=False, interpolation="linear"):
    return _t(np.quantile(np.asarray(x), np.asarray(q), axis=dim, keepdims=keepdim, method=interpolation))


def count_nonzero(x, dim=None):
    return _t(np.count_nonzero(np.asarray(x), axis=_axis(dim)))


def allclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    return builtins.bool(np.allclose(np.asarray(a), np.asarray(b), rtol, atol, equal_nan))


def isclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    return _t(np.isclose(np.asarray(a), np.asarray(b), rtol, atol, equal_nan))


def equal(a, b):
    return builtins.bool(np.shape(a) == np.shape(b) and np.array_equal(np.asarray(a), np.asarray(b)))


def norm(x, p="fro", dim=None, keepdim=False, dtype=None):
    x = np.asarray(x)
    if dim is None and p == "fro":
        return _t(np.sqrt(np.sum(np.abs(x) ** 2)))
    if dim is None:
        return _t(np.linalg.norm(x.ravel(), ord=p))
    if isinstance(dim, (list, tuple)) and len(dim) == 2 and p in ("fro", "nuc", None):
        return _t(np.linalg.norm(x, ord=p if p != "fro" else "fro", axis=tuple(dim), keepdims=keepdim))
    if p == "fro" or p is None:
        p = 2
    return _t(np.linalg.norm(x, ord=p, axis=_axis(dim), keepdims=keepdim))


def dist(a, b, p=2):
    return _t(np.linalg.norm((np.asarray(a) - np.asarray(b)).ravel(), ord=p))


# ---------------------------------------------------------------- elementwise math
def _ew(fn):
    def f(x, *a, **k):
        k.pop("out", None)
        return _t(fn(np.asarray(x) if not isinstance(x, np.ndarray) else x, *a, **k))
    return f


abs = absolute = _ew(np.abs)
sqrt = _ew(np.sqrt)
exp = _ew(np.exp)
exp2 = _ew(np.exp2)
expm1 = _ew(np.expm1)
log = _ew(np.log)
log2 = _ew(np.log2)
log10 = _ew(np.log10)
log1p = _ew(np.log1p)
sin = _ew(np.sin)
cos = _ew(np.cos)
tan = _ew(np.tan)
asin = arcsin = _ew(np.arcsin)
acos = arccos = _ew(np.arccos)
atan = arctan = _ew(np.arctan)
sinh = _ew(np.sinh)
cosh = _ew(np.cosh)
tanh = _ew(np.tanh)
asinh = arcsinh = _ew(np.arcsinh)
acosh = arccosh = _ew(np.arccosh)
atanh = arctanh = _ew(np.arctanh)
floor = _ew(np.floor)
ceil = _ew(np.ceil)
trunc = fix = _ew(np.trunc)
sign = _ew(np.sign)
sgn = _ew(lambda z: np.where(z == 0, 0, z / np.where(z == 0, 1, np.abs(z))))
square = _ew(np.square)
reciprocal = _ew(np.reciprocal)
neg = negative = _ew(np.negative)
conj = conj_physical = _ew(np.conj)
angle = _ew(np.angle)
isnan = _ew(np.isnan)
isinf = _ew(np.isinf)
isfinite = _ew(np.isfinite)
isreal = _ew(np.isreal)
signbit = _ew(np.signbit)
deg2rad = _ew(np.deg2rad)
rad2deg = _ew(np.rad2deg)
logical_not = _ew(np.logical_not)
sinc = _ew(np.sinc)
heaviside = _ew(np.heaviside)


def real(x):
    return _t(np.real(np.asarray(x)))


def imag(x):
    return _t(np.imag(np.asarray(x)))


def round(x, decimals=0):
    return _t(np.round(np.asarray(x), decimals))


def rsqrt(x):
    return _t(1.0 / np.sqrt(np.asarray(x)))


def sigmoid(x):
    return _t(1.0 / (1.0 + np.exp(-np.asarray(x))))


def frac(x):
    x = np.asarray(x)
    return _t(x - np.trunc(x))


def pow(a, b):
    return _t(np.power(np.asarray(a) if not isinstance(a, np.ndarray) else a, b))


float_power = pow


def atan2(a, b):
    return _t(np.arctan2(np.asarray(a), np.asarray(b)))


arctan2 = atan2


def hypot(a, b):
    return _t(np.hypot(np.asarray(a), np.asarray(b)))


def fmod(a, b):
    return _t(np.fmod(np.asarray(a), b))


def remainder(a, b):
    return _t(np.remainder(np.asarray(a), b))


def maximum(a, b):
    return _t(np.maximum(np.asarray(a), np.asarray(b)))


def minimum(a, b):
    return _t(np.minimum(np.asarray(a), np.asarray(b)))


fmax, fmin = maximum, minimum


def clamp(x, min=None, max=None):
    x = np.asarray(x) if not isinstance(x, np.ndarray) else x
    if min is not None:
        x = np.maximum(x, min)
    if max is not None:
        x = np.minimum(x, max)
    return _t(x)


clip = clamp


def nan_to_num(x, nan=0.0, posinf=None, neginf=None):
    return _t(np.nan_to_num(np.asarray(x), nan=nan, posinf=posinf, neginf=neginf))


def add(a, b, alpha=1):
    return _t(np.asarray(a) + np.asarray(b) * alpha)


def sub(a, b, alpha=1):
    return _t(np.asarray(a) - np.asarray(b) * alpha)


subtract = sub


def mul(a, b):
    return _t(np.asarray(a) * np.asarray(b))


multiply = mul


def div(a, b, rounding_mode=None):
    return _t(np.asarray(a)).div(b, rounding_mode)


divide = true_divide = div


def floor_divide(a, b):
    return _t(np.floor_divide(np.asarray(a), b))


def logical_and(a, b):
    return _t(np.logical_and(np.asarray(a), np.asarray(b)))


def logical_or(a, b):
    return _t(np.logical_or(np.asarray(a), np.asarray(b)))


def logical_xor(a, b):
    return _t(np.logical_xor(np.asarray(a), np.asarray(b)))


def eq(a, b):
    return _t(np.asarray(a) == np.asarray(b))


def ne(a, b):
    return _t(np.asarray(a) != np.asarray(b))


def lt(a, b):
    return _t(np.asarray(a) < np.asarray(b))


def le(a, b):
    return _t(np.asarray(a) <= np.asarray(b))


def gt(a, b):
    return _t(np.asarray(a) > np.asarray(b))


def ge(a, b):
    return _t(np.asarray(a) >= np.asarray(b))


def erf(x):
    from scipy.special import erf as _erf
    return _t(_erf(np.asarray(x)))


def erfc(x):
    from scipy.special import erfc as _erfc
    return _t(_erfc(np.asarray(x)))


def erfinv(x):
    from scipy.special import erfinv as _erfinv
    return _t(_erfinv(np.asarray(x)))


def lgamma(x):
    from scipy.special import gammaln
    return _t(gammaln(np.asarray(x)))


def trapezoid(y, x=None, dx=None, dim=-1):
    y = np.asarray(y)
    if x is not None:
        return _t(np.trapezoid(y, np.asarray(x), axis=dim))
    return _t(np.trapezoid(y, dx=1.0 if dx is None else dx, axis=dim))


trapz = trapezoid


def cumulative_trapezoid(y, x=None, dx=None, dim=-1):
    from scipy.integrate import cumulative_trapezoid as ct
    return _t(ct(np.asarray(y), None if x is None else np.asarray(x), dx=1.0 if dx is None else dx, axis=dim))


def histc(x, bins=100, min=0, max=0):
    x = np.asarray(x)
    if min == max:
        min, max = x.min(), x.max()
    return _t(np.histogram(x, bins=bins, range=(min, max))[0].astype(float))


# ---------------------------------------------------------------- threads, compile, grad mode
_THREADS = [1]


def set_num_threads(n):
    _THREADS[0] = builtins.int(n)


def get_num_threads():
    return _THREADS[0]


def set_num_interop_threads(n):
    pass


def get_num_interop_threads():
    return 1


def compile(fn=None, *a, **k):
    if fn is None:
        return lambda f: f
    return fn


class _NullCtx:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __call__(self, fn):
        return fn


no_grad = enable_grad = inference_mode = set_grad_enabled = _NullCtx


def is_grad_enabled():
    return False


def is_inference_mode_enabled():
    return False


def use_deterministic_algorithms(*a, **k):
    pass


def set_printoptions(*a, **k):
    pass


def jit_script(fn):
    return fn


# ---------------------------------------------------------------- submodules
def _module(name, **attrs):
    m = types.ModuleType("torch." + name)
    m.__dict__.update(attrs)
    sys.modules["torch." + name] = m
    return m


def _np_linalg_error():
    return np.linalg.LinAlgError


_Eigh = collections.namedtuple("eigh", ["eigenvalues", "eigenvectors"])
_Eig = collections.namedtuple("eig", ["eigenvalues", "eigenvectors"])
_Lstsq = collections.namedtuple("lstsq", ["solution", "residuals", "rank", "singular_values"])
_SVD = collections.namedtuple("svd", ["U", "S", "Vh"])
_QR = collections.namedtuple("qr", ["Q", "R"])
_Slog = collections.namedtuple("slogdet", ["sign", "logabsdet"])


def _eigh(A, UPLO="L"):
    w, v = np.linalg.eigh(np.asarray(A), UPLO=UPLO)
    return _Eigh(_t(w), _t(v))


def _eigvalsh(A, UPLO="L"):
    return _t(np.linalg.eigvalsh(np.asarray(A), UPLO=UPLO))


def _eig(A):
    w, v = np.linalg.eig(np.asarray(A))
    return _Eig(_t(w.astype(np.complex128)), _t(v.astype(np.complex128)))


def _eigvals(A):
    return _t(np.linalg.eigvals(np.asarray(A)).astype(np.complex128))


def _lnorm(x, ord=None, dim=None, keepdim=False, dtype=None):
    x = np.asarray(x)
    if dim is None and ord is None:
        return _t(np.sqrt(np.sum(np.abs(x) ** 2)))
    if dim is None:
        return _t(np.linalg.norm(x if x.ndim <= 2 else x.ravel(), ord=ord))
    return _t(np.linalg.norm(x, ord=ord, axis=_axis(dim), keepdims=keepdim))


def _vnorm(x, ord=2, dim=None, keepdim=False, dtype=None):
    x = np.asarray(x)
    if dim is None:
        x, dim = x.ravel(), 0
    a = np.abs(x)
    if ord == np.inf or ord == "inf":
        return _t(np.max(a, axis=_axis(dim), keepdims=keepdim))
    if ord == 0:
        return _t(np.count_nonzero(a, axis=_axis(dim)).astype(float))
    return _t(np.sum(a ** ord, axis=_axis(dim), keepdims=keepdim) ** (1.0 / ord))


def _mnorm(x, ord="fro", dim=(-2, -1), keepdim=False, dtype=None):
    return _t(np.linalg.norm(np.asarray(x), ord=ord, axis=tuple(dim), keepdims=keepdim))


def _lstsq(A, B, rcond=None, driver=None):
    A, B = np.asarray(A), np.asarray(B)
    if A.ndim == 2:
        sol, res, rank, sv = np.linalg.lstsq(A, B, rcond=rcond)
        return _Lstsq(_t(sol), _t(res), _t(rank), _t(sv))
    sol = np.stack([np.linalg.lstsq(a, b, rcond=rcond)[0] for a, b in zip(A.reshape(-1, *A.shape[-2:]),
                                                                          B.reshape(-1, *B.shape[-2:]))])
    return _Lstsq(_t(sol.reshape(A.shape[:-2] + sol.shape[-2:])), _t(np.zeros(0)), None, None)


def _svd(A, full_matrices=True, driver=None):
    U, S, Vh = np.linalg.svd(np.asarray(A), full_matrices=full_matrices)
    return _SVD(_t(U), _t(S), _t(Vh))


def _qr(A, mode="reduced"):
    Q, R = np.linalg.qr(np.asarray(A), mode=mode)
    return _QR(_t(Q), _t(R))


def _slogdet(A):
    s, l = np.linalg.slogdet(np.asarray(A))
    return _Slog(_t(s), _t(l))


def _cholesky(A, upper=False):
    L = np.linalg.cholesky(np.asarray(A))
    return _t(np.swapaxes(L, -1, -2).conj() if upper else L)


def _solve(A, B, left=True):
    return _t(np.linalg.solve(np.asarray(A), np.asarray(B)))


def _matrix_exp(A):
    from scipy.linalg import expm
    A = np.asarray(A)
    if A.ndim == 2:
        return _t(expm(A))
    flat = A.reshape(-1, *A.shape[-2:])
    return _t(np.stack([expm(a) for a in flat]).reshape(A.shape))


linalg = _module(
    "linalg", eigh=_eigh, eigvalsh=_eigvalsh, eig=_eig, eigvals=_eigvals, norm=_lnorm, vector_norm=_vnorm,
    matrix_norm=_mnorm, det=lambda A: _t(np.linalg.det(np.asarray(A))), inv=lambda A: _t(np.linalg.inv(np.asarray(A))),
    pinv=lambda A, *a, **k: _t(np.linalg.pinv(np.asarray(A))), solve=_solve, lstsq=_lstsq, svd=_svd,
    svdvals=lambda A: _t(np.linalg.svd(np.asarray(A), compute_uv=False)), qr=_qr, slogdet=_slogdet,
    cholesky=_cholesky, matrix_exp=_matrix_exp, matrix_rank=lambda A, *a, **k: _t(np.linalg.matrix_rank(np.asarray(A))),
    cross=lambda a, b, dim=-1: _t(np.cross(np.asarray(a), np.asarray(b), axis=dim)),
    multi_dot=lambda ms: _t(np.linalg.multi_dot([np.asarray(m) for m in ms])),
    matmul=matmul, vecdot=lambda a, b, dim=-1: _t(np.sum(np.conj(np.asarray(a)) * np.asarray(b), axis=dim)),
    LinAlgError=np.linalg.LinAlgError)

det = linalg.det
inverse = linalg.inv
pinverse = linalg.pinv
svd_ = linalg.svd
matrix_exp = _matrix_exp
logdet = lambda A: _t(np.log(np.linalg.det(np.asarray(A))))
slogdet = _slogdet
cholesky = _cholesky
symeig = None


def _fftwrap(fn):
    def f(x, n=None, dim=-1, norm=None):
        return _t(fn(np.asarray(x), n=n, axis=dim, norm=norm))
    return f


def _fftnwrap(fn):
    def f(x, s=None, dim=None, norm=None):
        return _t(fn(np.asarray(x), s=s, axes=dim, norm=norm))
    return f


fft = _module(
    "fft", fft=_fftwrap(np.fft.fft), ifft=_fftwrap(np.fft.ifft), rfft=_fftwrap(np.fft.rfft),
    irfft=_fftwrap(np.fft.irfft), hfft=_fftwrap(np.fft.hfft), ihfft=_fftwrap(np.fft.ihfft),
    fft2=_fftnwrap(np.fft.fft2) if False else (lambda x, s=None, dim=(-2, -1), norm=None:
                                               _t(np.fft.fft2(np.asarray(x), s=s, axes=dim, norm=norm))),
    ifft2=lambda x, s=None, dim=(-2, -1), norm=None: _t(np.fft.ifft2(np.asarray(x), s=s, axes=dim, norm=norm)),
    fftn=_fftnwrap(np.fft.fftn), ifftn=_fftnwrap(np.fft.ifftn), rfftn=_fftnwrap(np.fft.rfftn),
    irfftn=_fftnwrap(np.fft.irfftn),
    fftshift=lambda x, dim=None: _t(np.fft.fftshift(np.asarray(x), axes=dim)),
    ifftshift=lambda x, dim=None: _t(np.fft.ifftshift(np.asarray(x), axes=dim)),
    fftfreq=lambda n, d=1.0, **k: _t(np.fft.fftfreq(n, d)), rfftfreq=lambda n, d=1.0, **k: _t(np.fft.rfftfreq(n, d)))


def _sp(name):
    def f(x, *a):
        import scipy.special as ss
        return _t(getattr(ss, name)(*([np.asarray(v) for v in a] + [np.asarray(x)] if name == "jv" else
                                       [np.asarray(x)] + [np.asarray(v) for v in a])))
    return f


def _bessel_j(n, x):
    import scipy.special as ss
    return _t(ss.jv(np.asarray(n), np.asarray(x)))


special = _module(
    "special", bessel_j0=_sp("j0"), bessel_j1=_sp("j1"), bessel_y0=_sp("y0"), bessel_y1=_sp("y1"),
    i0=_sp("i0"), i0e=_sp("i0e"), i1=_sp("i1"), i1e=_sp("i1e"), erf=erf, erfc=erfc, erfinv=erfinv, erfcx=_sp("erfcx"),
    gammaln=lgamma, expit=sigmoid, logit=_sp("logit"), sinc=sinc, xlogy=lambda a, b: _t(np.asarray(a) * np.log(b)),
    logsumexp=logsumexp, ndtr=_sp("ndtr"), ndtri=_sp("ndtri"), log_ndtr=_sp("log_ndtr"), digamma=_sp("digamma"),
    polygamma=lambda n, x: _t(__import__("scipy.special", fromlist=["polygamma"]).polygamma(n, np.asarray(x))),
    spherical_bessel_j0=lambda x: _t(np.sinc(np.asarray(x) / np.pi)),
    legendre_polynomial_p=lambda x, n: _t(__import__("scipy.special", fromlist=["eval_legendre"]).eval_legendre(
        np.asarray(n), np.asarray(x))),
    bessel_j=_bessel_j)


class _Ctx:
    def __init__(self):
        self.saved_tensors = ()
        self.needs_input_grad = ()
        self.materialize_grads = True

    def save_for_backward(self, *t):
        self.saved_tensors = t

    def mark_non_differentiable(self, *a):
        pass

    def mark_dirty(self, *a):
        pass

    def set_materialize_grads(self, v):
        pass


class Function:
    @classmethod
    def apply(cls, *args, **kw):
        ctx = _Ctx()
        if hasattr(cls, "setup_context") and "ctx" not in cls.forward.__code__.co_varnames[:1]:
            out = cls.forward(*args, **kw)
            cls.setup_context(ctx, args, out)
            return out
        return cls.forward(ctx, *args, **kw)


def _no_grad_fn(*a, **k):
    raise RuntimeError("gradients are not available in the browser (torchnp has no autograd)")


autograd = _module("autograd", Function=Function, grad=_no_grad_fn, backward=_no_grad_fn, no_grad=no_grad,
                   enable_grad=enable_grad, set_grad_enabled=set_grad_enabled, gradcheck=_no_grad_fn,
                   functional=types.SimpleNamespace(jacobian=_no_grad_fn, hessian=_no_grad_fn))
sys.modules["torch.autograd.function"] = _module("autograd.function", Function=Function,
                                                  FunctionCtx=_Ctx, once_differentiable=lambda f: f)
autograd.function = sys.modules["torch.autograd.function"]
sys.modules["torch.autograd.functional"] = autograd.functional

cuda = _module("cuda", is_available=lambda: False, device_count=lambda: 0, current_device=lambda: 0,
               synchronize=lambda *a: None, empty_cache=lambda: None,
               mem_get_info=lambda *a: (0, 0), get_device_name=lambda *a: "none",
               manual_seed=lambda *a: None, manual_seed_all=lambda *a: None,
               OutOfMemoryError=MemoryError, is_initialized=lambda: False)
backends = _module("backends", mps=types.SimpleNamespace(is_available=lambda: False, is_built=lambda: False),
                   cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
                   cudnn=types.SimpleNamespace(allow_tf32=False, deterministic=False, benchmark=False),
                   opt_einsum=types.SimpleNamespace(enabled=True))
mps = _module("mps", is_available=lambda: False)


class _Dataset:
    def __iter__(self):
        raise RuntimeError("torch datasets are not available in the browser")


utils = _module("utils")
utils.data = _module("utils.data", Dataset=_Dataset, IterableDataset=_Dataset,
                     DataLoader=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no DataLoader in the browser")),
                     get_worker_info=lambda: None)
utils.checkpoint = _module("utils.checkpoint", checkpoint=lambda fn, *a, **k: fn(*a))


class _Module:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return self.forward(*a, **k)

    def parameters(self):
        return iter(())

    def eval(self):
        return self

    def train(self, mode=True):
        return self


nn = _module("nn", Module=_Module, Parameter=lambda t, requires_grad=True: _t(t))
nn.functional = _module("nn.functional",
                        conv1d=lambda *a, **k: _no_grad_fn(),
                        pad=lambda x, pad, mode="constant", value=0.0: _t(np.pad(
                            np.asarray(x), [(0, 0)] * (np.ndim(x) - len(pad) // 2)
                            + [(pad[2 * i], pad[2 * i + 1]) for i in reversed(range(len(pad) // 2))],
                            mode="constant" if mode == "constant" else {"reflect": "reflect", "replicate": "edge",
                                                                         "circular": "wrap"}[mode],
                            **({"constant_values": value} if mode == "constant" else {}))),
                        relu=lambda x: _t(np.maximum(np.asarray(x), 0)), softplus=lambda x, beta=1.0: _t(
                            np.logaddexp(0, beta * np.asarray(x)) / beta),
                        normalize=lambda x, p=2.0, dim=1, eps=1e-12: _t(np.asarray(x) / np.maximum(
                            np.linalg.norm(np.asarray(x), ord=p, axis=dim, keepdims=True), eps)),
                        mse_loss=lambda a, b, reduction="mean": _t(np.mean((np.asarray(a) - np.asarray(b)) ** 2)),
                        cosine_similarity=lambda a, b, dim=1, eps=1e-8: _t(np.sum(np.asarray(a) * np.asarray(b), dim) / np.maximum(
                            np.linalg.norm(np.asarray(a), axis=dim) * np.linalg.norm(np.asarray(b), axis=dim), eps)))
F = nn.functional
optim = _module("optim")

_C = types.SimpleNamespace(_LinAlgError=np.linalg.LinAlgError, _get_tracing_state=lambda: None)
_dynamo = _module("_dynamo", disable=lambda fn=None, *a, **k: fn if fn is not None else (lambda f: f),
                  is_compiling=lambda: False, config=types.SimpleNamespace(), reset=lambda: None)
compiler = _module("compiler", is_compiling=lambda: False, disable=_dynamo.disable)
jit = _module("jit", script=jit_script, is_scripting=lambda: False, is_tracing=lambda: False, ignore=lambda f=None, **k: f)
version = types.SimpleNamespace(__version__=__version__, cuda=None, git_version="numpy")
testing = _module("testing", assert_close=lambda a, b, **k: np.testing.assert_allclose(
    np.asarray(a), np.asarray(b), rtol=k.get("rtol", 1.3e-6), atol=k.get("atol", 1e-5)))
types_ = None
LongTensor = DoubleTensor = FloatTensor = BoolTensor = Tensor
strided = "strided"
contiguous_format = preserve_format = "contiguous"
pi = math.pi
e = math.e
inf = math.inf
nan = math.nan
newaxis = None

_me = sys.modules[__name__]
sys.modules["torch"] = _me
_me.__path__ = []
for _name in ("linalg", "fft", "special", "autograd", "cuda", "backends", "mps", "utils", "nn", "optim", "_dynamo",
              "compiler", "jit", "testing"):
    setattr(_me, _name, sys.modules["torch." + _name])


# ---------------------------------------------------------------- the few torch-only spellings in torchspin's source
def _dtype_is_complex(d):
    return np.issubdtype(np.dtype(d), np.complexfloating)


def _dtype_is_floating_point(d):
    return np.issubdtype(np.dtype(d), np.floating)


_me._dtype_is_complex = _dtype_is_complex
_me._dtype_is_floating_point = _dtype_is_floating_point


def patch_package(root):
    """Rewrite the attributes of torch dtypes that NumPy dtypes lack (``x.dtype.is_complex``,
    ``dtype.is_floating_point``) as calls, in every .py file below root. Returns the files changed."""
    import os
    import re
    pat = re.compile(r"\b([A-Za-z_][\w.]*?dtype)\.is_(complex|floating_point)\b(?!\s*\()")
    changed = []
    for base, _dirs, files in os.walk(root):
        for f in files:
            if not f.endswith(".py"):
                continue
            path = os.path.join(base, f)
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            new = pat.sub(lambda m: f"torch._dtype_is_{m.group(2)}({m.group(1)})", src)
            if new != src:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(new)
                changed.append(path)
    return changed


# ---------------------------------------------------------------- 32-bit NumPy (Pyodide, WebAssembly)
def _wasm32_compat():
    """On 32-bit platforms (Pyodide runs on wasm32) NumPy's index type intp is int32, and a few NumPy functions refuse
    int64 index arrays under the 'safe' casting rule. Code written for 64-bit machines (torch.long is int64, and torchspin
    passes np.int64 arrays to np.repeat and np.bincount) then fails; these wrappers cast index arguments to intp first."""
    if np.dtype(np.intp).itemsize >= 8 or getattr(np, "_torchnp_wasm32", False):
        return
    np._torchnp_wasm32 = True
    import builtins
    pyint = builtins.int          # this module's int is torch.int (a dtype)

    def ix(a):
        if isinstance(a, np.ndarray):
            return a.astype(np.intp) if a.dtype.kind in "iu" and a.dtype != np.intp else a
        if isinstance(a, np.integer):
            return pyint(a)
        if isinstance(a, (list, tuple)):
            return type(a)(ix(v) for v in a)
        return a

    def ixarr(a):
        a = np.asarray(a)
        return a.astype(np.intp) if a.dtype.kind in "iu" and a.dtype != np.intp else a

    _repeat, _bincount, _tile, _take = np.repeat, np.bincount, np.tile, np.take
    _unravel, _ravel_multi = np.unravel_index, np.ravel_multi_index

    def repeat(a, repeats, axis=None):
        return _repeat(a, ix(repeats), axis=axis)

    def bincount(x, weights=None, minlength=0):
        return _bincount(ixarr(x), weights=weights, minlength=pyint(minlength))

    def tile(A, reps):
        return _tile(A, ix(reps) if not np.isscalar(reps) or isinstance(reps, np.integer) else reps)

    def take(a, indices, axis=None, out=None, mode="raise"):
        return _take(a, ix(indices) if not np.isscalar(indices) else indices, axis=axis, out=out, mode=mode)

    def unravel_index(indices, shape, order="C"):
        return _unravel(ixarr(indices), ix(tuple(shape)) if not np.isscalar(shape) else pyint(shape), order=order)

    def ravel_multi_index(multi_index, dims, mode="raise", order="C"):
        return _ravel_multi(tuple(ixarr(m) for m in multi_index), ix(tuple(dims)), mode=mode, order=order)

    for f in (repeat, bincount, tile, take, unravel_index, ravel_multi_index):
        f.__doc__ = getattr(np, f.__name__).__doc__
        setattr(np, f.__name__, f)


_wasm32_compat()
