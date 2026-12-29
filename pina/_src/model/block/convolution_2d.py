"""Module for the Continuous 2D Convolution class."""

import torch
from pina._src.model.block.convolution import BaseContinuousConv
from pina._src.model.block.integral import Integral


class ContinuousConvBlock(BaseContinuousConv):
    r"""
    Continuous Convolutional block.

    The class expects the input to be in the form:
    :math:`[B \times N_{in} \times N \times D]`, where :math:`B` is the
    batch_size, :math:`N_{in}` is the number of input fields, :math:`N`
    the number of points in the mesh, :math:`D` the dimension of the problem.
    In particular:

    *   :math:`D` is the number of spatial variables + 1. The last column must
        contain the field value. For example for 2D problems :math:`D=3` and
        the tensor will be something like ``[first coordinate, second
        coordinate, field value]``.
    *   :math:`N_{in}` represents the number of vectorial function presented.
        For example a vectorial function :math:`f = [f_1, f_2]` will have
        :math:`N_{in}=2`.

    .. seealso::

        **Original reference**:
        Coscia, D., Meneghetti, L., Demo, N. et al.
        *A continuous convolutional trainable filter for modelling unstructured
        data*. Comput Mech 72, 253-265 (2023).
        DOI `<https://doi.org/10.1007/s00466-023-02291-1>`_

    :Example:

        >>> import torch
        >>> from pina.model.block import ContinuousConvBlock
        >>> class MLP(torch.nn.Module):
        ...     def __init__(self):
        ...         super().__init__()
        ...         self.model = torch.nn.Sequential(
        ...             torch.nn.Linear(2, 8), torch.nn.ReLU(),
        ...             torch.nn.Linear(8, 8), torch.nn.ReLU(),
        ...             torch.nn.Linear(8, 1)
        ...         )
        ...     def forward(self, x):
        ...         return self.model(x)
        >>> stride = {
        ...     "domain": [10, 10],
        ...     "start": [0, 0],
        ...     "jumps": [3, 3],
        ...     "direction": [1, 1],
        ... }
        >>> conv = ContinuousConvBlock(1, 2, [3, 3], stride, MLP)
    """

    def __init__(
        self,
        input_numb_field,
        output_numb_field,
        filter_dim,
        stride,
        model=None,
        optimize=False,
        no_overlap=False,
        neighbor_search=None,
    ):
        """
        Initialization of the :class:`ContinuousConvBlock` class.

        :param int input_numb_field: The number of input fields.
        :param int output_numb_field: The number of input fields.
        :param filter_dim: The shape of the filter.
        :type filter_dim: list[int] | tuple[int]
        :param dict stride: The stride of the filter.
        :param torch.nn.Module model: The neural network for inner
            parametrization. Default is ``None``.
        :param bool optimize: If ``True``, optimization is performed on the
            continuous filter. It should be used only when the training points
            are fixed. If ``model`` is in ``eval`` mode, it is reset to
            ``False``. Default is ``False``.
        :param bool no_overlap: If ``True``, optimization is performed on the
            transposed continuous filter. It should be used only when the filter
            positions do not overlap for different strides.
            Default is ``False``.
        :param NeighborSearch neighbor_search: The neighbor search strategy
            used to find the mesh points inside each filter stride. If ``None``,
            :class:`BoxSearch` is used. Default is ``None``.

        .. note::
            If ``optimize=True``, the filter can be use either in ``forward``
            or in ``transpose`` mode, not both.

        :Example:
            >>> class MLP(torch.nn.Module):
            ...     def __init__(self) -> None:
            ...         super().__init__()
            ...         self. model = torch.nn.Sequential(
            ...             torch.nn.Linear(2, 8),
            ...             torch.nn.ReLU(),
            ...             torch.nn.Linear(8, 8),
            ...             torch.nn.ReLU(),
            ...             torch.nn.Linear(8, 1)
            ...         )
            ...     def forward(self, x):
            ...         return self.model(x)
            >>> dim = [3, 3]
            >>> stride = {
            ...     "domain": [10, 10],
            ...     "start": [0, 0],
            ...     "jumps": [3, 3],
            ...     "direction": [1, 1.]
            ... }
            >>> conv = ContinuousConv2D(1, 2, dim, stride, MLP)
            >>> conv
                ContinuousConv2D(
                (_net): ModuleList(
                    (0): MLP(
                    (model): Sequential(
                        (0): Linear(in_features=2, out_features=8, bias=True)
                        (1): ReLU()
                        (2): Linear(in_features=8, out_features=8, bias=True)
                        (3): ReLU()
                        (4): Linear(in_features=8, out_features=1, bias=True)
                    )
                    )
                    (1): MLP(
                    (model): Sequential(
                        (0): Linear(in_features=2, out_features=8, bias=True)
                        (1): ReLU()
                        (2): Linear(in_features=8, out_features=8, bias=True)
                        (3): ReLU()
                        (4): Linear(in_features=8, out_features=1, bias=True)
                    )
                    )
                )
                )
        """
        super().__init__(
            input_numb_field=input_numb_field,
            output_numb_field=output_numb_field,
            filter_dim=filter_dim,
            stride=stride,
            model=model,
            optimize=optimize,
            no_overlap=no_overlap,
            neighbor_search=neighbor_search,
        )

        # integral routine
        self._integral = Integral("discrete")

        # create the network
        self._net = self._spawn_networks(model)

        # stride for continuous convolution overridden
        self._stride = self._stride._stride_discrete

        # Define variables
        self._index = None
        self._grid = None
        self._grid_transpose = None

    def _spawn_networks(self, model):
        """
        Create a collection of kernels

        :param torch.nn.Module model: A neural network model.
        :raises ValueError: If the model is not a subclass of
            ``torch.nn.Module``.
        :return: A list of models.
        :rtype: torch.nn.ModuleList
        """
        nets = []
        if self._net is None:
            for _ in range(self._input_numb_field * self._output_numb_field):
                tmp = ContinuousConvBlock.DefaultKernel(len(self._dim), 1)
                nets.append(tmp)
        else:
            if not isinstance(model, object):
                raise ValueError(
                    "Expected a python class inheriting from torch.nn.Module"
                )

            for _ in range(self._input_numb_field * self._output_numb_field):
                tmp = model()
                if not isinstance(tmp, torch.nn.Module):
                    raise ValueError(
                        "The python class must be inherited from"
                        " torch.nn.Module. See the docstring for"
                        " an example."
                    )
                nets.append(tmp)

        return torch.nn.ModuleList(nets)

    def _extract_mapped_points(self, batch_idx, index, x):
        """
        Extract mapped points in the filter.

        :param int batch_idx: The batch index.
        :param NeighborIndex index: The compact neighbor index.
        :param torch.Tensor x: Input tensor of shape ``[channel, N, dim]``.
        :return: Mapped coordinates, field values, point indices, the number
            of points per stride, and optional pair weights for each channel.
        :rtype: tuple
        """
        n_channels = x.shape[0]
        stride = self._stride.to(device=x.device, dtype=x.dtype)

        mapped_coords = []
        values = []
        point_indices = []
        counts_channels = []
        weights_channels = []

        for channel_idx in range(n_channels):
            lead_idx = batch_idx * n_channels + channel_idx
            point_idx, stride_idx, counts, weights = index.lead_pairs(lead_idx)

            channel_x = x[channel_idx]
            points = channel_x[point_idx]
            mapped_coords.append(points[:, :-1] - stride[stride_idx])
            values.append(points[:, -1])
            point_indices.append(point_idx)
            counts_channels.append(counts)
            weights_channels.append(weights)

        return (
            mapped_coords,
            values,
            point_indices,
            counts_channels,
            weights_channels,
        )

    def _find_index(self, X):
        """
        Extract indeces for convolution.

        :param torch.Tensor X: The input tensor.
        """
        # store the neighbor masks for each stride
        self._index = self._neighbor_search(X, self._stride, self._dim)

    def _make_grid_forward(self, X):
        """
        Create forward convolution grid.

        :param torch.Tensor X: The input tensor.
        """
        # filter dimension + number of points in output grid
        filter_dim = len(self._dim)
        number_points = len(self._stride)

        # initialize the grid
        grid = torch.zeros(
            size=(
                X.shape[0],
                self._output_numb_field,
                number_points,
                filter_dim + 1,
            ),
            device=X.device,
            dtype=X.dtype,
        )
        grid[..., :-1] = self._stride + self._dim * 0.5

        # saving the grid
        self._grid = grid.detach()

    def _make_grid_transpose(self, X):
        """
        Create transpose convolution grid.

        :param torch.Tensor X: The input tensor.
        """
        # initialize to all zeros
        tmp = torch.zeros_like(X).as_subclass(torch.Tensor)
        tmp[..., :-1] = X[..., :-1]

        # save on tmp
        self._grid_transpose = tmp

    def _make_grid(self, X, type_):
        """
        Create convolution grid.

        :param torch.Tensor X: The input tensor.
        :param str type_: The type of convolution.
            Available options are: ``forward`` and ``inverse``.
        :raises TypeError: If the type is not in the available options.
        """
        # choose the type of convolution
        if type_ == "forward":
            self._make_grid_forward(X)
            return
        if type_ == "inverse":
            self._make_grid_transpose(X)
            return
        raise TypeError

    def _initialize_convolution(self, X, type_="forward"):
        """
        Initialize the convolution by setting a grid and computing the index to
        find the points inside the filter.

        :param torch.Tensor X: The input tensor.
        :param str type_: The type of convolution. Available options are:
            ``forward`` and ``inverse``. Default is ``forward``.
        """

        # variable for the convolution
        self._make_grid(X, type_)

        # calculate the index
        self._find_index(X)

    def forward(self, X):
        """
        Forward pass.

        :param torch.Tensor x: The input tensor.
        :return: The output tensor.
        :rtype: torch.Tensor
        """

        # initialize convolution
        if self.training:  # we choose what to do based on optimization
            self._choose_initialization(X, type_="forward")

        else:  # we always initialize on testing
            self._initialize_convolution(X, "forward")

        # create convolutional array
        conv = self._grid.clone().detach()

        # total number of fields
        tot_dim = self._output_numb_field * self._input_numb_field

        for batch_idx, x in enumerate(X):

            # extract mapped points
            mapped_coords, values, _, counts_channels, weights_channels = (
                self._extract_mapped_points(batch_idx, self._index, x)
            )

            # compute the convolution

            # storing intermidiate results for each channel convolution
            res_tmp = []
            # for each field
            for idx_conv in range(tot_dim):
                # index for each input field
                idx = idx_conv % self._input_numb_field
                # extract filter
                net = self._net[idx_conv]
                # calculate filter value
                staked_output = net(mapped_coords[idx])
                if weights_channels[idx] is not None:
                    staked_output = (
                        staked_output.flatten() * weights_channels[idx]
                    )
                # perform integral for all strides in one field
                integral = self._integral(
                    staked_output, values[idx], counts_channels[idx]
                )
                res_tmp.append(integral)

            # stacking integral results
            res_tmp = torch.stack(res_tmp)

            # sum filters (for each input fields) in groups
            # for different ouput fields
            conv[batch_idx, ..., -1] = res_tmp.reshape(
                self._output_numb_field, self._input_numb_field, -1
            ).sum(1)
        return conv

    def transpose_no_overlap(self, integrals, X):
        """
        Transpose pass in the layer for no-overlapping filters.

        :param torch.Tensor integrals: The weights for the transpose convolution.
            Expected shape :math:`[B, N_{in}, N]`.
        :param torch.Tensor X: The input data.
            Expected shape :math:`[B, N_{in}, M,  D]`.
        :return: Feed forward transpose convolution.
            Expected shape: :math:`[B, N_{out}, M,  D]`.
        :rtype: torch.Tensor

        .. note::
            This function is automatically called when ``.transpose()``
            method is used and ``no_overlap=True``
        """

        # initialize convolution
        if self.training:  # we choose what to do based on optimization
            self._choose_initialization(X, type_="inverse")

        else:  # we always initialize on testing
            self._initialize_convolution(X, "inverse")

        # initialize grid
        X = self._grid_transpose.clone().detach()
        conv_transposed = self._grid_transpose.clone().detach()

        # total number of dim
        tot_dim = self._input_numb_field * self._output_numb_field

        for batch_idx, x in enumerate(X):

            # extract mapped points
            mapped_coords, _, _, counts_channels, weights_channels = (
                self._extract_mapped_points(batch_idx, self._index, x)
            )

            # compute the transpose convolution

            # total number of fields
            res_tmp = []

            # for each field
            for idx_conv in range(tot_dim):
                # index for each output field
                idx = idx_conv % self._output_numb_field
                # index for each input field
                idx_in = idx_conv % self._input_numb_field
                # extract input for each field
                single_channel_input = mapped_coords[idx]
                rep_idx = counts_channels[idx]
                integral = integrals[batch_idx, idx_in, :].repeat_interleave(
                    rep_idx
                )
                # extract filter
                net = self._net[idx_conv]
                # perform transpose convolution for all strides in one field
                staked_output = net(single_channel_input).flatten()
                if weights_channels[idx] is not None:
                    staked_output = staked_output * weights_channels[idx]
                integral = staked_output * integral
                res_tmp.append(integral)

            # stacking integral results and sum
            # filters (for each input fields) in groups
            # for different output fields
            res_tmp = (
                torch.stack(res_tmp)
                .reshape(self._input_numb_field, self._output_numb_field, -1)
                .sum(0)
            )
            conv_transposed[batch_idx, ..., -1] = res_tmp

        return conv_transposed

    def transpose_overlap(self, integrals, X):
        """
        Transpose pass in the layer for overlapping filters.

        :param torch.Tensor integrals: The weights for the transpose convolution.
            Expected shape :math:`[B, N_{in}, N]`.
        :param torch.Tensor X: The input data.
            Expected shape :math:`[B, N_{in}, M,  D]`.
        :return: Feed forward transpose convolution.
            Expected shape: :math:`[B, N_{out}, M,  D]`.
        :rtype: torch.Tensor

        .. note:: This function is automatically called when ``.transpose()``
            method is used and ``no_overlap=False``
        """

        # initialize convolution
        if self.training:  # we choose what to do based on optimization
            self._choose_initialization(X, type_="inverse")

        else:  # we always initialize on testing
            self._initialize_convolution(X, "inverse")

        # initialize grid
        X = self._grid_transpose.clone().detach()
        conv_transposed = self._grid_transpose.clone().detach()

        for batch_idx, x in enumerate(X):

            # extract mapped points
            (
                mapped_coords,
                _,
                point_indices,
                counts_channels,
                weights_channels,
            ) = self._extract_mapped_points(batch_idx, self._index, x)

            channel_results = []
            for idx_channel_out in range(self._output_numb_field):
                local_coords = mapped_coords[idx_channel_out]
                point_idx = point_indices[idx_channel_out]
                counts = counts_channels[idx_channel_out]
                weights = weights_channels[idx_channel_out]

                if local_coords.shape[0] == 0:
                    channel_results.append(
                        torch.zeros(
                            self._grid_transpose.shape[2],
                            device=X.device,
                            dtype=X.dtype,
                        )
                    )
                    continue

                channel_sum = None
                for idx_channel_in in range(self._input_numb_field):
                    idx_conv = (
                        idx_channel_out * self._input_numb_field
                        + idx_channel_in
                    )
                    net = self._net[idx_conv]
                    staked_output = net(local_coords).flatten()
                    if weights is not None:
                        staked_output = staked_output * weights
                    stride_weights = integrals[
                        batch_idx, idx_channel_in
                    ].repeat_interleave(counts)
                    integral = staked_output * stride_weights
                    if channel_sum is None:
                        channel_sum = integral
                    else:
                        channel_sum = channel_sum + integral

                channel_results.append(
                    torch.zeros(
                        self._grid_transpose.shape[2],
                        device=X.device,
                        dtype=X.dtype,
                    ).index_add(0, point_idx, channel_sum)
                )

            conv_transposed[batch_idx, ..., -1] = torch.stack(
                channel_results
            )

        return conv_transposed
