package deepwit.examples.plotting

import dimwit.*
import io.circe.Json
import io.circe.literal.json

import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.util.Base64
import javax.imageio.ImageIO

/** The schema every plot of the examples declares; dedav4s draws with Vega-Lite 5. */
val vegaLiteSchema = "https://vega.github.io/schema/vega-lite/v5.json"

/** A greyscale image as a Vega-Lite image mark: rows from the top, columns from the left.
  *
  * Vega-Lite has a mark for a picture but none for a grid of pixels, so the pixels are written as a PNG and embedded
  * in the spec. Everything else the examples plot is plain Vega-Lite.
  *
  * @param size the width and height it is drawn at, in pixels of the page; by default one per pixel of the image.
  * @param smooth whether the browser smooths it when it draws it larger or smaller than it is.
  */
def image[Rows: Label, Columns: Label](
    pixels: Tensor2[Rows, Columns, UInt8],
    title: String,
    size: Option[Int] = None,
    smooth: Boolean = false
): Json =
  val values = pixels.asInt32.toArray
  val picture = BufferedImage(values.head.length, values.length, BufferedImage.TYPE_BYTE_GRAY)
  for row <- values.indices; column <- values(row).indices do
    val grey = values(row)(column)
    picture.setRGB(column, row, (grey << 16) | (grey << 8) | grey)
  imageMark(picture, title, size, smooth)

/** A colour image as a Vega-Lite image mark: rows from the top, columns from the left, and red, green, blue (and
  * alpha, if the channel axis holds four values) along the channel axis.
  */
def colourImage[Rows: Label, Columns: Label, Channels: Label](
    pixels: Tensor3[Rows, Columns, Channels, UInt8],
    title: String,
    size: Option[Int] = None,
    smooth: Boolean = false
): Json =
  val channels = pixels.shape(Axis[Channels])
  require(channels == 3 || channels == 4, s"A colour image needs 3 (RGB) or 4 (RGBA) channels, but has $channels.")
  val values = pixels.asInt32.toArray
  val picture = BufferedImage(
    values.head.length,
    values.length,
    if channels == 4 then BufferedImage.TYPE_INT_ARGB else BufferedImage.TYPE_INT_RGB
  )
  for row <- values.indices; column <- values(row).indices do
    val pixel = values(row)(column)
    val alpha = if channels == 4 then pixel(3) else 255
    picture.setRGB(column, row, (alpha << 24) | (pixel(0) << 16) | (pixel(1) << 8) | pixel(2))
  imageMark(picture, title, size, smooth)

private def imageMark(picture: BufferedImage, title: String, size: Option[Int], smooth: Boolean): Json =
  val png = ByteArrayOutputStream()
  ImageIO.write(picture, "png", png)
  val url = "data:image/png;base64," + Base64.getEncoder.encodeToString(png.toByteArray)
  val width = size.getOrElse(picture.getWidth)
  val height = size.getOrElse(picture.getHeight)
  json"""{
    "title": $title,
    "data": {"values": [{"url": $url}]},
    "mark": {"type": "image", "width": $width, "height": $height, "smooth": $smooth},
    "encoding": {"url": {"field": "url", "type": "nominal"}}
  }"""
