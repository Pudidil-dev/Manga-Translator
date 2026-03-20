"""
Smart Text Renderer - Phase 1 Fix for Text Overflow

Ensures text FITS inside bubble contours with:
- Binary search for optimal font size
- 10% padding from edges
- Pixel-based text wrapping
- Truncation with "..." fallback
- Configurable font_scale (0.5 - 2.0)
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


class SmartTextRenderer:
    """
    Render text that FITS inside bubble contours.

    Algorithm:
    1. Detect bubble contour bounds
    2. Calculate safe text area (with configurable padding)
    3. Binary search for optimal font size
    4. Wrap text based on actual pixel width
    5. Verify text fits, truncate with "..." if needed

    Supports user-configurable font_scale (0.5 - 2.0)
    """

    # Default configuration
    DEFAULT_MIN_FONT_SIZE = 8
    DEFAULT_MAX_FONT_SIZE = 24
    DEFAULT_FONT_SCALE = 1.0
    DEFAULT_PADDING_RATIO = 0.10  # 10% padding from edges

    def __init__(
        self,
        font_path: Optional[str] = None,
        font_scale: float = 1.0,
        min_font_size: int = 8,
        max_font_size: int = 24,
        padding_ratio: float = 0.10
    ):
        """
        Initialize SmartTextRenderer.

        Args:
            font_path: Path to font file (TTF)
            font_scale: User font scale multiplier (0.5 - 2.0)
            min_font_size: Minimum allowed font size in pixels
            max_font_size: Maximum allowed font size in pixels
            padding_ratio: Padding from bubble edges (0.0 - 0.5)
        """
        self.font_path = font_path
        self.font_scale = max(0.5, min(2.0, font_scale))
        self.min_font_size = max(6, min_font_size)
        self.max_font_size = max(self.min_font_size, max_font_size)
        self.padding_ratio = max(0.05, min(0.3, padding_ratio))

        # Font cache for performance
        self._font_cache: Dict[int, ImageFont.FreeTypeFont] = {}

        # Log font path for debugging
        if self.font_path:
            logger.debug(f"SmartTextRenderer initialized with font: {self.font_path}")
        else:
            logger.warning("SmartTextRenderer: No font path provided, will use fallback")

    def _get_font(self, size: int) -> ImageFont.FreeTypeFont:
        """Get font at specified size (cached)."""
        if size not in self._font_cache:
            try:
                if self.font_path and os.path.exists(self.font_path):
                    self._font_cache[size] = ImageFont.truetype(self.font_path, size=size)
                    logger.debug(f"Loaded font {self.font_path} at size {size}")
                else:
                    # Try system fonts that support Unicode
                    logger.warning(f"Primary font not found: {self.font_path}, trying fallbacks")
                    fallback_fonts = [
                        "C:/Windows/Fonts/arial.ttf",
                        "C:/Windows/Fonts/segoeui.ttf",
                        "C:/Windows/Fonts/tahoma.ttf",
                    ]
                    loaded = False
                    for fallback in fallback_fonts:
                        if os.path.exists(fallback):
                            try:
                                self._font_cache[size] = ImageFont.truetype(fallback, size=size)
                                logger.info(f"Using fallback font: {fallback}")
                                loaded = True
                                break
                            except Exception as e:
                                logger.warning(f"Failed to load {fallback}: {e}")
                                continue
                    if not loaded:
                        # Last resort - PIL default (may not support Unicode)
                        logger.error("No Unicode font available! Text may render as boxes.")
                        try:
                            self._font_cache[size] = ImageFont.load_default(size=size)
                        except TypeError:
                            self._font_cache[size] = ImageFont.load_default()
            except Exception as e:
                logger.error(f"Font loading failed: {e}, using PIL default")
                try:
                    self._font_cache[size] = ImageFont.load_default(size=size)
                except TypeError:
                    self._font_cache[size] = ImageFont.load_default()
        return self._font_cache[size]
        return self._font_cache[size]

    def _calculate_safe_area(
        self,
        contour: np.ndarray
    ) -> Tuple[int, int, int, int]:
        """
        Calculate safe text area inside contour with padding.

        Returns:
            (x, y, width, height) of safe area
        """
        x, y, w, h = cv2.boundingRect(contour)

        # Apply padding (10% from each edge by default)
        pad_x = int(w * self.padding_ratio)
        pad_y = int(h * self.padding_ratio)

        safe_x = x + pad_x
        safe_y = y + pad_y
        safe_w = w - 2 * pad_x
        safe_h = h - 2 * pad_y

        # Ensure minimum dimensions
        safe_w = max(10, safe_w)
        safe_h = max(10, safe_h)

        return safe_x, safe_y, safe_w, safe_h

    def _wrap_text_by_pixel_width(
        self,
        text: str,
        max_width: int,
        font: ImageFont.FreeTypeFont,
        draw: ImageDraw.ImageDraw
    ) -> List[str]:
        """
        Wrap text based on actual pixel width, not character count.

        Args:
            text: Text to wrap
            max_width: Maximum width in pixels
            font: Font to use for measurement
            draw: ImageDraw instance for text measurement

        Returns:
            List of wrapped lines
        """
        if not text:
            return []

        words = text.split()
        if not words:
            return []

        lines = []
        current_line = []

        for word in words:
            # Try adding word to current line
            test_line = ' '.join(current_line + [word])
            line_width = draw.textlength(test_line, font=font)

            if line_width <= max_width:
                current_line.append(word)
            else:
                # Word doesn't fit
                if current_line:
                    # Save current line
                    lines.append(' '.join(current_line))
                    current_line = [word]
                else:
                    # Single word too long - try to break it
                    broken = self._break_long_word(word, max_width, font, draw)
                    if len(broken) > 1:
                        lines.extend(broken[:-1])
                        current_line = [broken[-1]] if broken[-1] else []
                    else:
                        current_line = [word]

        # Add remaining line
        if current_line:
            lines.append(' '.join(current_line))

        return lines

    def _break_long_word(
        self,
        word: str,
        max_width: int,
        font: ImageFont.FreeTypeFont,
        draw: ImageDraw.ImageDraw
    ) -> List[str]:
        """Break a long word into multiple parts that fit."""
        if draw.textlength(word, font=font) <= max_width:
            return [word]

        parts = []
        current = ""

        for char in word:
            test = current + char
            if draw.textlength(test, font=font) <= max_width:
                current = test
            else:
                if current:
                    parts.append(current)
                current = char

        if current:
            parts.append(current)

        return parts if parts else [word]

    def _measure_text_block(
        self,
        lines: List[str],
        font: ImageFont.FreeTypeFont,
        draw: ImageDraw.ImageDraw,
        line_spacing: float = 1.2
    ) -> Tuple[int, int]:
        """
        Measure total dimensions of wrapped text block.

        Returns:
            (width, height) of text block
        """
        if not lines:
            return 0, 0

        max_width = max(draw.textlength(line, font=font) for line in lines)

        # Get font metrics for line height
        bbox = font.getbbox("Ay")
        line_height = int((bbox[3] - bbox[1]) * line_spacing)
        total_height = line_height * len(lines)

        return int(max_width), total_height

    def _find_optimal_font_size(
        self,
        text: str,
        safe_w: int,
        safe_h: int,
        draw: ImageDraw.ImageDraw
    ) -> Tuple[int, List[str]]:
        """
        Use binary search to find optimal font size that fits.

        Args:
            text: Text to render
            safe_w: Safe area width
            safe_h: Safe area height
            draw: ImageDraw for measurements

        Returns:
            (font_size, wrapped_lines)
        """
        # Apply font_scale to max font size
        scaled_max = int(self.max_font_size * self.font_scale)
        scaled_min = self.min_font_size

        low = scaled_min
        high = scaled_max

        best_size = scaled_min
        best_lines = []

        while low <= high:
            mid = (low + high) // 2

            font = self._get_font(mid)
            lines = self._wrap_text_by_pixel_width(text, safe_w, font, draw)
            width, height = self._measure_text_block(lines, font, draw)

            if width <= safe_w and height <= safe_h:
                # Fits! Try larger
                best_size = mid
                best_lines = lines
                low = mid + 1
            else:
                # Doesn't fit, try smaller
                high = mid - 1

        return best_size, best_lines

    def _truncate_text(
        self,
        text: str,
        safe_w: int,
        safe_h: int,
        font_size: int,
        draw: ImageDraw.ImageDraw
    ) -> List[str]:
        """
        Truncate text with "..." if it still doesn't fit at minimum font size.

        Returns:
            Truncated lines that fit
        """
        font = self._get_font(font_size)

        # Calculate how many lines we can fit
        bbox = font.getbbox("Ay")
        line_height = int((bbox[3] - bbox[1]) * 1.2)
        max_lines = max(1, safe_h // line_height)

        # Wrap text
        lines = self._wrap_text_by_pixel_width(text, safe_w, font, draw)

        if len(lines) <= max_lines:
            return lines

        # Need to truncate
        truncated = lines[:max_lines]

        # Add "..." to last line
        last_line = truncated[-1]
        ellipsis = "..."

        while last_line and draw.textlength(last_line + ellipsis, font=font) > safe_w:
            last_line = last_line[:-1].rstrip()

        truncated[-1] = last_line + ellipsis

        return truncated

    def render_to_bubble(
        self,
        image: np.ndarray,
        text: str,
        contour: np.ndarray
    ) -> np.ndarray:
        """
        Render text inside a bubble contour.

        Args:
            image: Image in BGR format (OpenCV)
            text: Text to render
            contour: Bubble contour from cv2.findContours

        Returns:
            Image with text rendered (modified in-place)
        """
        if not text or contour is None:
            return image

        try:
            # Convert to PIL for text rendering
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_image)

            # Calculate safe area with padding
            safe_x, safe_y, safe_w, safe_h = self._calculate_safe_area(contour)

            if safe_w < 10 or safe_h < 10:
                logger.warning("Safe area too small for text rendering")
                return image

            # Find optimal font size using binary search
            font_size, lines = self._find_optimal_font_size(text, safe_w, safe_h, draw)

            # If no lines fit, use minimum size and truncate
            if not lines:
                font_size = self.min_font_size
                lines = self._truncate_text(text, safe_w, safe_h, font_size, draw)

            if not lines:
                logger.warning("Could not fit any text in bubble")
                return image

            # Verify fit one more time
            font = self._get_font(font_size)
            width, height = self._measure_text_block(lines, font, draw)

            # If still doesn't fit, truncate
            if height > safe_h:
                lines = self._truncate_text(text, safe_w, safe_h, font_size, draw)
                width, height = self._measure_text_block(lines, font, draw)

            # Calculate line height
            bbox = font.getbbox("Ay")
            line_height = int((bbox[3] - bbox[1]) * 1.2)

            # Center text block vertically
            total_height = line_height * len(lines)
            text_y = safe_y + (safe_h - total_height) // 2

            # Draw each line centered horizontally
            for line in lines:
                line_width = draw.textlength(line, font=font)
                text_x = safe_x + (safe_w - line_width) // 2

                draw.text((text_x, text_y), line, font=font, fill=(0, 0, 0))
                text_y += line_height

            # Convert back to BGR and update image in-place
            image[:, :, :] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        except Exception as e:
            logger.warning(f"SmartTextRenderer.render_to_bubble failed: {e}")

        return image

    def render_osb(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        text: str
    ) -> np.ndarray:
        """
        Render text for OSB (text outside speech bubbles) with outline.

        Args:
            image: Full image in BGR format
            bbox: (x1, y1, x2, y2) bounding box
            text: Text to render

        Returns:
            Image with text rendered (modified in-place)
        """
        if not text:
            return image

        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1

        if w < 10 or h < 10:
            return image

        try:
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_image)

            # Calculate safe area with padding
            pad_x = int(w * self.padding_ratio)
            pad_y = int(h * self.padding_ratio)
            safe_w = max(10, w - 2 * pad_x)
            safe_h = max(10, h - 2 * pad_y)
            safe_x = x1 + pad_x
            safe_y = y1 + pad_y

            # Find optimal font size
            font_size, lines = self._find_optimal_font_size(text, safe_w, safe_h, draw)

            if not lines:
                font_size = self.min_font_size
                lines = self._truncate_text(text, safe_w, safe_h, font_size, draw)

            if not lines:
                return image

            font = self._get_font(font_size)

            # Calculate line height
            bbox_font = font.getbbox("Ay")
            line_height = int((bbox_font[3] - bbox_font[1]) * 1.2)

            # Center text block
            total_height = line_height * len(lines)
            text_y = safe_y + (safe_h - total_height) // 2

            # Draw each line with outline
            for line in lines:
                line_width = draw.textlength(line, font=font)
                text_x = safe_x + (safe_w - line_width) // 2

                # White outline
                for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)]:
                    draw.text((text_x + dx, text_y + dy), line, font=font, fill=(255, 255, 255))

                # Black text
                draw.text((text_x, text_y), line, font=font, fill=(0, 0, 0))
                text_y += line_height

            # Update image in-place
            image[:, :, :] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        except Exception as e:
            logger.warning(f"SmartTextRenderer.render_osb failed: {e}")

        return image


def create_renderer(
    font_path: Optional[str] = None,
    font_scale: float = 1.0,
    min_font_size: int = 8,
    max_font_size: int = 24,
    padding_ratio: float = 0.10
) -> SmartTextRenderer:
    """
    Factory function to create a SmartTextRenderer instance.

    Args:
        font_path: Path to font file (TTF)
        font_scale: User font scale multiplier (0.5 - 2.0)
        min_font_size: Minimum allowed font size in pixels
        max_font_size: Maximum allowed font size in pixels
        padding_ratio: Padding from bubble edges (0.0 - 0.5)

    Returns:
        SmartTextRenderer instance
    """
    return SmartTextRenderer(
        font_path=font_path,
        font_scale=font_scale,
        min_font_size=min_font_size,
        max_font_size=max_font_size,
        padding_ratio=padding_ratio
    )
