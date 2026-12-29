"""Module for utility functions for the convolutional layer."""

from abc import ABCMeta, abstractmethod
from itertools import product
import torch


class NeighborIndex:
    r"""
    Compact representation of the neighbor pairs between mesh points and
    filter strides.

    Pairs are sorted by leading index (batch and channel), stride, and point
    index. The number of pairs belonging to each leading index and stride is
    stored in ``counts_per_stride``.

    :param torch.Tensor pair_point_idx: The mesh point index of each pair.
    :param torch.Tensor pair_stride_idx: The stride index of each pair.
    :param torch.Tensor pair_lead_idx: The leading index (batch and channel) of
        each pair.
    :param torch.Tensor counts_per_stride: The number of pairs for each leading
        index and stride. Shape is ``[n_lead, n_strides]``.
    :param tuple lead_shape: The shape of the leading dimensions, e.g.
        ``(batch, channels)``.
    :param torch.Tensor pair_weight: Optional weight for each neighbor pair.
        It must have the same length and ordering as ``pair_point_idx``.
        Default is ``None``.
    """

    def __init__(
        self,
        pair_point_idx,
        pair_stride_idx,
        pair_lead_idx,
        counts_per_stride,
        lead_shape,
        pair_weight=None,
    ):
        self.pair_point_idx = pair_point_idx
        self.pair_stride_idx = pair_stride_idx
        self.pair_lead_idx = pair_lead_idx
        self.counts_per_stride = counts_per_stride
        self.lead_shape = tuple(lead_shape)
        if pair_weight is not None:
            if pair_weight.shape[0] != pair_point_idx.shape[0]:
                raise ValueError(
                    "pair_weight must have the same length as pair_point_idx."
                )
        self.pair_weight = pair_weight

        lead_counts = counts_per_stride.sum(dim=-1)
        zeros = torch.zeros(
            1, dtype=lead_counts.dtype, device=lead_counts.device
        )
        self._lead_indptr = torch.cat((zeros, torch.cumsum(lead_counts, 0)))

    @property
    def n_strides(self):
        """
        The number of strides.

        :return: The number of strides.
        :rtype: int
        """
        return self.counts_per_stride.shape[1]

    def lead_pairs(self, lead_idx):
        """
        Get the neighbor pairs for a single leading index.

        :param int lead_idx: The leading index.
        :return: A tuple containing point indices, stride indices, the number
            of pairs per stride, and optional pair weights.
        :rtype: tuple
        """
        start = int(self._lead_indptr[lead_idx].item())
        end = int(self._lead_indptr[lead_idx + 1].item())
        weights = None
        if self.pair_weight is not None:
            weights = self.pair_weight[start:end]
        return (
            self.pair_point_idx[start:end],
            self.pair_stride_idx[start:end],
            self.counts_per_stride[lead_idx],
            weights,
        )


def _masks_to_neighbor_index(masks):
    """
    Convert stacked boolean neighbor masks to a compact neighbor index.

    :param torch.Tensor masks: Boolean masks of shape
        ``[n_strides, *lead_shape, n_points]``.
    :return: The compact neighbor index.
    :rtype: NeighborIndex
    """
    n_strides, *lead_shape, n_points = masks.shape
    permuted = masks.movedim(0, -2).reshape(-1, n_strides, n_points)
    nonzero = torch.nonzero(permuted, as_tuple=False)
    counts_per_stride = permuted.sum(dim=-1)
    return NeighborIndex(
        pair_point_idx=nonzero[:, 2],
        pair_stride_idx=nonzero[:, 1],
        pair_lead_idx=nonzero[:, 0],
        counts_per_stride=counts_per_stride,
        lead_shape=lead_shape,
    )


class NeighborSearch(metaclass=ABCMeta):
    r"""
    Base class for neighbor search strategies in continuous convolution.

    A neighbor search strategy determines which mesh points fall inside each
    filter stride. The input is expected in the form
    :math:`[B \times N_{in} \times N \times D]`, where the last column contains
    the field value. The method returns a :class:`NeighborIndex` with the
    compact point-stride pairs for every stride.
    """

    @abstractmethod
    def __call__(self, x, stride, filter_dim):
        """
        Compute the neighbor index for every stride.

        :param torch.Tensor x: The input tensor.
        :param torch.Tensor stride: The stride positions.
        :param torch.Tensor filter_dim: The filter dimensions.
        :return: The compact neighbor index.
        :rtype: NeighborIndex
        """


class BoxSearch(NeighborSearch):
    r"""
    Neighbor search inside an axis-aligned filter box.

    This is the default neighbor search strategy. A point belongs to a stride
    if it falls inside the filter domain
    :math:`[\text{stride}, \text{stride} + \text{filter_dim}]`.

    :Example:

        >>> from pina._src.model.block.utils_convolution import BoxSearch
        >>> x = torch.rand(1, 1, 10, 3)
        >>> stride = torch.rand(4, 2)
        >>> filter_dim = torch.tensor([0.5, 0.5])
        >>> neighbor_index = BoxSearch()(x, stride, filter_dim)
    """

    def __call__(self, x, stride, filter_dim):
        """
        Compute the neighbor index for every stride.

        :param torch.Tensor x: The input tensor.
        :param torch.Tensor stride: The stride positions.
        :param torch.Tensor filter_dim: The filter dimensions.
        :return: The compact neighbor index.
        :rtype: NeighborIndex
        """
        masks = torch.stack(
            [
                check_point(x, current_stride, filter_dim)
                for current_stride in stride
            ],
            dim=0,
        )
        return _masks_to_neighbor_index(masks)


class GridSearch(NeighborSearch):
    r"""
    Neighbor search based on stride coordinate lookup.

    The stride coordinates along each dimension are collected and sorted. The
    candidate strides for every point are then retrieved with
    :func:`torch.searchsorted`, avoiding a full scan of the mesh for every
    stride. This strategy is exact and works for regular Cartesian strides as
    well as arbitrary stride positions.

    :Example:

        >>> from pina._src.model.block.utils_convolution import GridSearch
        >>> x = torch.rand(1, 1, 10, 3)
        >>> stride = torch.rand(4, 2)
        >>> filter_dim = torch.tensor([0.5, 0.5])
        >>> neighbor_index = GridSearch()(x, stride, filter_dim)
    """

    def __call__(self, x, stride, filter_dim):
        """
        Compute the neighbor index for every stride.

        :param torch.Tensor x: The input tensor.
        :param torch.Tensor stride: The stride positions.
        :param torch.Tensor filter_dim: The filter dimensions.
        :return: The compact neighbor index.
        :rtype: NeighborIndex
        """
        filter_dim = torch.as_tensor(
            filter_dim, dtype=x.dtype, device=x.device
        )
        stride = torch.as_tensor(stride, dtype=x.dtype, device=x.device)

        coords = x[..., :-1]
        lead_shape = coords.shape[:-2]
        n_points, dim = coords.shape[-2:]
        coords_flat = coords.reshape(-1, n_points, dim)
        n_lead = coords_flat.shape[0]
        n_strides = stride.shape[0]
        num_points = n_lead * n_points

        # collect unique sorted stride coordinates and their linear lookup
        unique_dims = []
        stride_indices = []
        for d in range(dim):
            unique = torch.unique(stride[:, d], sorted=True)
            unique_dims.append(unique)
            stride_indices.append(
                torch.searchsorted(unique, stride[:, d].contiguous())
            )

        multipliers = [1] * dim
        for d in range(dim - 2, -1, -1):
            multipliers[d] = (
                multipliers[d + 1] * unique_dims[d + 1].numel()
            )

        lookup_size = 1
        for unique in unique_dims:
            lookup_size *= unique.numel()
        lookup = torch.full(
            (lookup_size,), -1, dtype=torch.long, device=x.device
        )
        linear = torch.zeros(
            n_strides, dtype=torch.long, device=x.device
        )
        for d in range(dim):
            linear = linear + stride_indices[d] * multipliers[d]
        lookup[linear] = torch.arange(n_strides, device=x.device)

        # retrieve candidate stride coordinates for every point
        points_flat = coords_flat.reshape(num_points, dim)
        candidates = []
        widths = []
        for d in range(dim):
            unique = unique_dims[d]
            coord = points_flat[:, d].contiguous()
            lower = torch.searchsorted(
                unique, coord - filter_dim[d], right=True
            )
            upper = torch.searchsorted(unique, coord, right=True)
            width = int((upper - lower).max().item())
            widths.append(width)
            if width == 0:
                candidates.append(None)
                continue
            indices = lower.unsqueeze(1) + torch.arange(
                width, device=x.device
            ).unsqueeze(0)
            valid = indices < upper.unsqueeze(1)
            candidates.append(
                torch.where(
                    valid,
                    indices,
                    torch.full_like(indices, -1),
                )
            )

        masks_flat = torch.zeros(
            (n_strides, num_points), dtype=torch.bool, device=x.device
        )

        if all(width > 0 for width in widths):
            for offset in product(*[range(width) for width in widths]):
                linear_candidate = torch.zeros(
                    num_points, dtype=torch.long, device=x.device
                )
                invalid = torch.zeros(
                    num_points, dtype=torch.bool, device=x.device
                )
                for d in range(dim):
                    index = candidates[d][:, offset[d]]
                    invalid = invalid | (index < 0)
                    linear_candidate = (
                        linear_candidate
                        + index.clamp(min=0) * multipliers[d]
                    )

                valid = ~invalid
                if not valid.any():
                    continue

                linear_candidate = linear_candidate.clamp(
                    min=0, max=lookup_size - 1
                )
                stride_candidate = lookup[linear_candidate]
                valid = valid & (stride_candidate >= 0)
                if not valid.any():
                    continue

                point_ids = torch.nonzero(
                    valid, as_tuple=False
                ).squeeze(1)
                stride_ids = stride_candidate[valid]

                # apply the exact box predicate to avoid floating point
                # discrepancies at the filter boundaries
                points_valid = points_flat[point_ids]
                strides_valid = stride[stride_ids]
                inside = torch.logical_and(
                    points_valid >= strides_valid,
                    points_valid < strides_valid + filter_dim,
                ).all(dim=-1)
                if not inside.any():
                    continue
                masks_flat[stride_ids[inside], point_ids[inside]] = True

        masks = masks_flat.view(
            (n_strides,) + tuple(lead_shape) + (n_points,)
        )
        return _masks_to_neighbor_index(masks)


class DiskSearch(NeighborSearch):
    r"""
    Radial neighbor search with truncated Gaussian weights.

    Points are selected if they fall inside a disk centered at the filter
    center :math:`\text{stride} + \text{filter_dim} / 2`:

    .. math::

        \|x_p - c_k\|_2 \le R.

    Each selected pair is weighted by a Gaussian truncated at radius ``R``:

    .. math::

        w_{p,k} = \exp\left(-\frac{\|x_p - c_k\|_2^2}{2\sigma^2}\right).

    The weights can optionally be normalized per stride so that they sum to
    one for each batch/channel and stride.

    :param float radius: The disk radius ``R``.
    :param float sigma: The Gaussian standard deviation. If ``None``, it is
        set to ``radius / 3``. Default is ``None``.
    :param bool normalize: If ``True``, normalize the weights per stride.
        Default is ``False``.

    :Example:

        >>> from pina._src.model.block.utils_convolution import DiskSearch
        >>> x = torch.rand(1, 1, 10, 3)
        >>> stride = torch.rand(4, 2)
        >>> filter_dim = torch.tensor([0.5, 0.5])
        >>> neighbor_index = DiskSearch(radius=0.3, sigma=0.1)(
        ...     x, stride, filter_dim
        ... )
    """

    def __init__(self, radius, sigma=None, normalize=False):
        """
        Initialization of the :class:`DiskSearch` class.

        :param float radius: The disk radius.
        :param float sigma: The Gaussian standard deviation. If ``None``, it is
            set to ``radius / 3``. Default is ``None``.
        :param bool normalize: If ``True``, normalize the weights per stride.
            Default is ``False``.
        """
        if (
            not isinstance(radius, (int, float))
            or isinstance(radius, bool)
            or radius <= 0
        ):
            raise ValueError("radius must be a positive number.")
        if sigma is None:
            sigma = radius / 3.0
        if (
            not isinstance(sigma, (int, float))
            or isinstance(sigma, bool)
            or sigma <= 0
        ):
            raise ValueError("sigma must be a positive number.")
        if not isinstance(normalize, bool):
            raise ValueError("normalize must be bool.")
        self._radius = float(radius)
        self._sigma = float(sigma)
        self._normalize = normalize

    @property
    def radius(self):
        """
        The disk radius.

        :return: The radius.
        :rtype: float
        """
        return self._radius

    @property
    def sigma(self):
        """
        The Gaussian standard deviation.

        :return: The standard deviation.
        :rtype: float
        """
        return self._sigma

    def __call__(self, x, stride, filter_dim):
        """
        Compute the weighted neighbor index for every stride.

        :param torch.Tensor x: The input tensor.
        :param torch.Tensor stride: The stride positions.
        :param torch.Tensor filter_dim: The filter dimensions.
        :return: The compact weighted neighbor index.
        :rtype: NeighborIndex
        """
        filter_dim = torch.as_tensor(
            filter_dim, dtype=x.dtype, device=x.device
        )
        stride = torch.as_tensor(stride, dtype=x.dtype, device=x.device)

        coords = x[..., :-1].detach()
        lead_shape = coords.shape[:-2]
        n_points, dim = coords.shape[-2:]
        coords_flat = coords.reshape(-1, n_points, dim)
        n_lead = coords_flat.shape[0]
        n_strides = stride.shape[0]

        # filter center
        centers = stride + filter_dim * 0.5

        # use a slightly enlarged bounding box as broad phase
        expanded_radius = self._radius * (1.0 + 1e-5) + 1e-7
        bbox_lower = centers - expanded_radius
        bbox_size = torch.full(
            (dim,),
            2.0 * expanded_radius,
            dtype=x.dtype,
            device=x.device,
        )
        candidates = GridSearch()(x, bbox_lower, bbox_size)

        pair_point_idx = candidates.pair_point_idx
        pair_stride_idx = candidates.pair_stride_idx
        pair_lead_idx = candidates.pair_lead_idx

        if pair_point_idx.numel() == 0:
            counts_per_stride = torch.zeros(
                (n_lead, n_strides),
                dtype=torch.long,
                device=x.device,
            )
            return NeighborIndex(
                pair_point_idx=pair_point_idx,
                pair_stride_idx=pair_stride_idx,
                pair_lead_idx=pair_lead_idx,
                counts_per_stride=counts_per_stride,
                lead_shape=lead_shape,
                pair_weight=torch.empty(
                    0, dtype=x.dtype, device=x.device
                ),
            )

        points = coords_flat[pair_lead_idx, pair_point_idx]
        pair_centers = centers[pair_stride_idx]
        dist_sq = (points - pair_centers).pow(2).sum(dim=-1)
        inside = dist_sq <= self._radius**2

        pair_point_idx = pair_point_idx[inside]
        pair_stride_idx = pair_stride_idx[inside]
        pair_lead_idx = pair_lead_idx[inside]
        dist_sq = dist_sq[inside]

        pair_weight = torch.exp(-dist_sq / (2.0 * self._sigma**2))

        group_ids = pair_lead_idx * n_strides + pair_stride_idx
        group_counts = torch.zeros(
            n_lead * n_strides, dtype=torch.long, device=x.device
        )
        group_counts.index_add_(
            0, group_ids, torch.ones_like(group_ids)
        )
        counts_per_stride = group_counts.view(n_lead, n_strides)

        if self._normalize and pair_weight.numel() > 0:
            group_weight = torch.zeros_like(group_counts, dtype=x.dtype)
            group_weight.index_add_(0, group_ids, pair_weight)
            pair_weight = pair_weight / group_weight[group_ids].clamp_min(
                torch.finfo(x.dtype).eps
            )

        return NeighborIndex(
            pair_point_idx=pair_point_idx,
            pair_stride_idx=pair_stride_idx,
            pair_lead_idx=pair_lead_idx,
            counts_per_stride=counts_per_stride,
            lead_shape=lead_shape,
            pair_weight=pair_weight,
        )


class TreeSearch(NeighborSearch):
    r"""
    Neighbor search based on a k-d tree.

    The mesh points are indexed with :class:`scipy.spatial.cKDTree`. For each
    stride, the tree is queried within the smallest ball containing the filter
    box and the candidates are then filtered with the exact box condition.
    This strategy is useful for unstructured meshes where stride coordinates
    are not on a regular grid.

    :Example:

        >>> from pina._src.model.block.utils_convolution import TreeSearch
        >>> x = torch.rand(1, 1, 10, 3)
        >>> stride = torch.rand(4, 2)
        >>> filter_dim = torch.tensor([0.5, 0.5])
        >>> neighbor_index = TreeSearch()(x, stride, filter_dim)
    """

    def __init__(self, leafsize=16):
        """
        Initialization of the :class:`TreeSearch` class.

        :param int leafsize: The leaf size of the k-d tree.
        """
        if not isinstance(leafsize, int):
            raise ValueError("leafsize must be int.")
        self._leafsize = leafsize

    def __call__(self, x, stride, filter_dim):
        """
        Compute the neighbor index for every stride.

        :param torch.Tensor x: The input tensor.
        :param torch.Tensor stride: The stride positions.
        :param torch.Tensor filter_dim: The filter dimensions.
        :return: The compact neighbor index.
        :rtype: NeighborIndex
        :raises ImportError: If ``scipy`` is not installed.
        """
        try:
            import numpy as np
            from scipy.spatial import cKDTree
        except ImportError as error:
            raise ImportError(
                "TreeSearch requires scipy. Install it with 'pip install scipy'."
            ) from error

        filter_dim = torch.as_tensor(
            filter_dim, dtype=x.dtype, device=x.device
        )
        stride = torch.as_tensor(stride, dtype=x.dtype, device=x.device)

        coords = x[..., :-1]
        lead_shape = coords.shape[:-2]
        n_points, dim = coords.shape[-2:]
        coords_flat = coords.reshape(-1, n_points, dim)
        n_lead = coords_flat.shape[0]
        n_strides = stride.shape[0]

        stride_np = stride.detach().cpu().numpy()
        filter_np = filter_dim.detach().cpu().numpy()
        centers = stride_np + filter_np / 2
        radius = float(np.linalg.norm(filter_np)) / 2
        radius = float(np.nextafter(radius, np.inf))

        masks = torch.zeros(
            (n_strides,) + tuple(lead_shape) + (n_points,),
            dtype=torch.bool,
            device=x.device,
        )

        for lead_idx in range(n_lead):
            points = coords_flat[lead_idx].detach().cpu().numpy()
            tree = cKDTree(points, leafsize=self._leafsize)
            neighbors = tree.query_ball_point(centers, r=radius)
            for stride_idx, indices in enumerate(neighbors):
                if len(indices) == 0:
                    continue
                indices_tensor = torch.as_tensor(
                    indices, dtype=torch.long, device=x.device
                )
                points_tensor = coords_flat[lead_idx][indices_tensor]
                current_stride = stride[stride_idx]
                inside = torch.logical_and(
                    points_tensor >= current_stride,
                    points_tensor < current_stride + filter_dim,
                ).all(dim=-1)
                selected = indices_tensor[inside]
                if selected.numel() == 0:
                    continue
                mask = masks[stride_idx].view(n_lead, n_points)
                mask[lead_idx, selected] = True

        return _masks_to_neighbor_index(masks)


def check_point(x, current_stride, dim):
    """
    Check if the point is in the current stride.

    :param torch.Tensor x: The input data.
    :param int current_stride: The current stride.
    :param int dim: The shape of the filter.
    :return: The indeces of the points in the current stride.
    :rtype: torch.Tensor
    """
    max_stride = current_stride + dim
    indeces = torch.logical_and(
        x[..., :-1] < max_stride, x[..., :-1] >= current_stride
    ).all(dim=-1)
    return indeces


def map_points_(x, filter_position):
    """
    The mapping function for n-dimensional case.

    :param torch.Tensor x: The two-dimensional input data.
    :param list[int] filter_position: The position of the filter.
    :return: The data mapped in-place.
    :rtype: torch.tensor
    """
    x.add_(-filter_position)

    return x


def optimizing(f):
    """
    Decorator to call the function only once per convolution direction and
    input shape.

    The initialization is recomputed when the batch shape, device, or dtype
    changes, so that ``optimize=True`` also works with a final incomplete batch.

    :param f: python function
    :type f: Callable
    """

    def wrapper(*args, **kwargs):
        """
        Wrapper function.

        :param args: The arguments of the function.
        :param kwargs: The keyword arguments of the function.
        """
        type_ = kwargs["type_"]
        if type_ not in ("forward", "inverse"):
            return f(*args, **kwargs)

        x = args[0]
        key = (tuple(x.shape), x.device, x.dtype)
        last_key = getattr(wrapper, f"_last_{type_}_key", None)
        if last_key == key:
            return None

        setattr(wrapper, f"_last_{type_}_key", key)
        if type_ == "forward":
            wrapper.has_run = True
        else:
            wrapper.has_run_inverse = True
        return f(*args, **kwargs)

    wrapper.has_run = False
    wrapper.has_run_inverse = False

    return wrapper
