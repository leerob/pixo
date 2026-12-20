/**
 * Calculate new dimensions maintaining aspect ratio.
 *
 * @param srcWidth - Original width
 * @param srcHeight - Original height
 * @param maxWidth - Maximum target width
 * @param maxHeight - Maximum target height
 * @returns New dimensions that fit within max bounds while maintaining aspect ratio
 */
export function calculateResizeDimensions(
	srcWidth: number,
	srcHeight: number,
	maxWidth: number,
	maxHeight: number
): { width: number; height: number } {
	const aspectRatio = srcWidth / srcHeight;

	let width = maxWidth;
	let height = Math.round(maxWidth / aspectRatio);

	if (height > maxHeight) {
		height = maxHeight;
		width = Math.round(maxHeight * aspectRatio);
	}

	return { width: Math.max(1, width), height: Math.max(1, height) };
}
