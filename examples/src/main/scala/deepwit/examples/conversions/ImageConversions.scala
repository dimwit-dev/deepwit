package deepwit.examples.conversions

import dimwit.*

import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import javax.imageio.ImageIO

/* Conversion from tensors of pixels to PNG images. It depends on nothing but DimWit and the JDK, so that it can move to
 * `dimwit.conversions` as it is.
 *
 * The first axis runs down the image and the second across it, as when the tensor is printed. For
 * `grey: Tensor2[Height, Width, UInt8]` and `photo: Tensor3[Height, Width, Channel, UInt8]`:
 *
 *   ImageConversions.toPng(grey)   // greyscale
 *   ImageConversions.toPng(photo)  // red, green, blue (and alpha, if the channel axis holds four values)
 */
object ImageConversions:

  /** The tensor as a greyscale PNG: rows from the top, columns from the left, 0 black and 255 white. Not available
    * inside `jit`, as the values of a traced tensor are unknown.
    */
  def toPng[Rows: Label, Columns: Label](pixels: Tensor2[Rows, Columns, UInt8]): Array[Byte] =
    val values = pixels.asInt32.toArray
    val picture = BufferedImage(values.head.length, values.length, BufferedImage.TYPE_BYTE_GRAY)
    for row <- values.indices; column <- values(row).indices do
      val grey = values(row)(column)
      picture.setRGB(column, row, (grey << 16) | (grey << 8) | grey)
    encoded(picture)

  /** The tensor as a colour PNG: rows from the top, columns from the left, and red, green, blue (and alpha, if the
    * channel axis holds four values) along the channel axis. Not available inside `jit`, as the values of a traced
    * tensor are unknown.
    */
  def toPng[Rows: Label, Columns: Label, Channels: Label](pixels: Tensor3[Rows, Columns, Channels, UInt8]): Array[Byte] =
    val channels = pixels.shape(Axis[Channels])
    require(channels == 3 || channels == 4, s"A colour image needs 3 (RGB) or 4 (RGBA) channels, but has $channels.")
    val values = pixels.asInt32.toArray
    val kind = if channels == 4 then BufferedImage.TYPE_INT_ARGB else BufferedImage.TYPE_INT_RGB
    val picture = BufferedImage(values.head.length, values.length, kind)
    for row <- values.indices; column <- values(row).indices do
      val pixel = values(row)(column)
      val alpha = if channels == 4 then pixel(3) else 255
      picture.setRGB(column, row, (alpha << 24) | (pixel(0) << 16) | (pixel(1) << 8) | pixel(2))
    encoded(picture)

  private def encoded(picture: BufferedImage): Array[Byte] =
    val png = ByteArrayOutputStream()
    ImageIO.write(picture, "png", png)
    png.toByteArray
