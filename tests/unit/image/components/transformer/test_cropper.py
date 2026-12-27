import pytest

from otary.geometry import LinearSpline, Polygon, Rectangle
from otary.image import Image


class TestTransformerImageCrop:

    def test_crop_error_clip_and_pad_true(self):
        img = Image.from_fillvalue(shape=(5, 5), value=0)
        with pytest.raises(ValueError):
            img.crop(x0=0, y0=0, x1=3, y1=3, clip=True, pad=True)

    def test_crop_error_clip_and_pad_false(self):
        img = Image.from_fillvalue(shape=(5, 5), value=0)
        with pytest.raises(ValueError):
            img.crop(x0=0, y0=0, x1=3, y1=3, clip=False, pad=False)


class TestTransformerImageCropClipping:

    def test_crop_error_clipping_error(self):
        img = Image.from_fillvalue(shape=(5, 5), value=0)
        with pytest.raises(ValueError):
            img.crop(x0=5, y0=0, x1=3, y1=3, clip=True)

    def test_crop_clipping(self):
        img = Image.from_fillvalue(shape=(5, 5), value=0)
        x0, y0, x1, y1 = 1, 1, 4, 3
        img.crop(x0=x0, y0=y0, x1=x1, y1=y1, clip=True)
        width_expected = x1 - x0
        height_expected = y1 - y0
        assert img.shape_array == (height_expected, width_expected)


class TestTransformerImageCropFromTopleft:

    def test_crop_from_topleft(self):
        img = Image.from_fillvalue(shape=(5, 5), value=0)
        width = 4
        height = 3
        img.crop_from_topleft(topleft=[1, 1], width=width, height=height)
        assert img.shape_array == (height, width)


class TestTransformerImageCropAxisAlignedBbox:

    def test_crop_axis_aligned_bbox(self):
        img = Image.from_fillvalue(shape=(5, 5), value=0)
        bbox = Rectangle.from_topleft_bottomright(topleft=[1, 1], bottomright=[4, 3])
        img.crop_from_axis_aligned_bbox(bbox)
        assert img.shape_array == (3, 4)


class TestTransformerImageCropAroundSegment:

    def test_crop_around_segment_horizontal(self):
        img = Image.from_fillvalue(shape=(5, 5), value=0)
        img, _, _, _ = img.crop_segment(
            segment=[[1, 2], [3, 2]], dim_crop_rect=(-1, 3), added_width=0
        )
        assert img.shape_array == (3, 2)

    def test_crop_around_segment_horizontal_with_segment_horizontal(self):
        img = Image.from_fillvalue(shape=(5, 5), value=0)
        img = img.crop_segment_faster(
            segment=[[1, 1], [3, 1]], dim_crop_rect=(-1, 3), added_width=0
        )
        assert img.shape_array == (3, 2)

    def test_crop_around_segment_horizontal_with_segment_vertical(self):
        img = Image.from_fillvalue(shape=(5, 5), value=0)
        img = img.crop_segment_faster(
            segment=[[1, 1], [1, 3]], dim_crop_rect=(-1, 3), added_width=0
        )
        assert img.shape_array == (3, 2)


class TestTransformerImageCropNextToRectangle:

    def test_crop_next_to_rectangle_default_params(self):
        img = Image.from_fillvalue(shape=(10, 10), value=0)
        rect = Rectangle.from_topleft_bottomright(topleft=[3, 3], bottomright=[5, 5])
        cropped_img = img.crop_from_rectangle_referential(rect=rect, rect_topleft_ix=0)
        assert cropped_img.shape_array == (2, 2)

    def test_crop_next_to_rectangle_custom_crop_dim(self):
        img = Image.from_fillvalue(shape=(10, 10), value=0)
        rect = Rectangle.from_topleft_bottomright(topleft=[3, 3], bottomright=[5, 5])
        cropped_img = img.crop_from_rectangle_referential(
            rect=rect, rect_topleft_ix=0, crop_dim=(3, 3)
        )
        assert cropped_img.shape_array == (3, 3)

    def test_crop_next_to_rectangle_with_crop_shift(self):
        img = Image.from_fillvalue(shape=(10, 10), value=0)
        img.asarray[4, 7] = 7
        img.asarray[4, 6] = 6
        img.asarray[4, 5] = 5
        img.asarray[4, 4] = 4
        img.asarray[4, 3] = 3
        rect = Rectangle.from_topleft_bottomright(topleft=[3, 3], bottomright=[5, 5])
        cropped_img = img.crop_from_rectangle_referential(
            rect=rect, rect_topleft_ix=0, crop_shift=(3, -1), crop_dim=(3, 3)
        )
        assert cropped_img.asarray[1, 1] == 5
        assert cropped_img.asarray[2, 2] == 0

    def test_crop_next_to_rectangle_invalid_crop_dim(self):
        img = Image.from_fillvalue(shape=(10, 10), value=0)
        rect = Rectangle.from_topleft_bottomright(topleft=[3, 3], bottomright=[5, 5])
        with pytest.raises(AssertionError):
            img.crop_from_rectangle_referential(
                rect=rect, rect_topleft_ix=0, crop_dim=(-1, -5)
            )

    def test_crop_next_to_rectangle_large_crop_dim(self):
        img = Image.from_fillvalue(shape=(10, 10), value=0)
        rect = Rectangle.from_topleft_bottomright(topleft=[3, 3], bottomright=[5, 5])
        cropped_img = img.crop_from_rectangle_referential(
            rect=rect, rect_topleft_ix=0, crop_dim=(10, 10)
        )
        assert cropped_img.shape_array == (10, 10)


class TestTransformerImageCropFromGeometry:

    def test_crop_from_linear_spline_horizontal(self):
        img = Image.from_fillvalue(shape=(100, 100, 3), value=0)
        spline = LinearSpline([[10, 50], [90, 50]])
        cropped_clip = img.crop_from_linear_spline(spline=spline, copy=True, clip=True)
        cropped_pad = img.crop_from_linear_spline(
            spline=spline, copy=True, clip=False, pad=True
        )
        assert cropped_clip.shape_array == (1, 80, 3)
        assert cropped_pad.shape_array == (1, 80, 3)

    def test_crop_from_linear_spline_vertical(self):
        img = Image.from_fillvalue(shape=(100, 100, 3), value=0)
        spline = LinearSpline([[50, 10], [50, 90]])
        cropped_clip = img.crop_from_linear_spline(spline=spline, copy=True, clip=True)
        cropped_pad = img.crop_from_linear_spline(
            spline=spline, copy=True, clip=False, pad=True
        )
        assert cropped_clip.shape_array == (80, 1, 3)
        assert cropped_pad.shape_array == (80, 1, 3)

    def test_crop_from_linear_spline_at_zero_border(self):
        img = Image.from_fillvalue(shape=(100, 100, 3), value=0)
        h_spline = LinearSpline([[10, 0], [90, 0]])
        v_spline = LinearSpline([[0, 10], [0, 90]])
        assert img.crop_from_linear_spline(
            spline=h_spline, copy=True, clip=True
        ).shape_array == (1, 80, 3)
        assert img.crop_from_linear_spline(
            spline=v_spline, copy=True, clip=True
        ).shape_array == (80, 1, 3)

    def test_crop_from_polygon_horizontal_and_vertical(self):
        img = Image.from_fillvalue(shape=(100, 100, 3), value=0)
        h_poly = Polygon([[10, 50], [50, 50], [90, 50]])
        v_poly = Polygon([[50, 10], [50, 50], [50, 90]])
        assert img.crop_from_polygon(
            polygon=h_poly, copy=True, clip=True
        ).shape_array == (1, 80, 3)
        assert img.crop_from_polygon(
            polygon=v_poly, copy=True, clip=True
        ).shape_array == (80, 1, 3)
        assert img.crop_from_polygon(
            polygon=h_poly, copy=True, clip=False, pad=True
        ).shape_array == (1, 80, 3)

    def test_crop_from_polygon_non_degenerate_unchanged(self):
        img = Image.from_fillvalue(shape=(100, 100, 3), value=0)
        poly = Polygon([[10, 20], [40, 20], [40, 60], [10, 60]])
        assert img.crop_from_polygon(
            polygon=poly, copy=True, clip=True
        ).shape_array == (40, 30, 3)

    def test_crop_from_linear_spline_single_point(self):
        img = Image.from_fillvalue(shape=(100, 100, 3), value=0)
        spline = LinearSpline([[25, 25], [25, 25]])
        assert img.crop_from_linear_spline(
            spline=spline, copy=True, clip=True
        ).shape_array == (1, 1, 3)
        assert img.crop_from_linear_spline(
            spline=spline, copy=True, clip=False, pad=True
        ).shape_array == (1, 1, 3)

    def test_crop_from_linear_spline_subpixel_vertical(self):
        img = Image.from_fillvalue(shape=(100, 100, 3), value=0)
        spline = LinearSpline([[10.2, 20.0], [10.8, 50.0]])
        assert img.crop_from_linear_spline(
            spline=spline, copy=True, clip=True
        ).shape_array == (30, 1, 3)
