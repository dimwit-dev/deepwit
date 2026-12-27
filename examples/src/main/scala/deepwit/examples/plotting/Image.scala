package deepwit.examples.plotting

import io.circe.Json
import io.circe.literal.json

import java.io.ByteArrayInputStream
import java.util.Base64
import javax.imageio.ImageIO

/** The schema every plot of the examples declares; dedav4s draws with Vega-Lite 5. */
val vegaLiteSchema = "https://vega.github.io/schema/vega-lite/v5.json"

/** A PNG, e.g. from `ImageConversions.toPng`, as a Vega-Lite image mark. Vega-Lite has a mark for a picture but none
  * for a grid of pixels, so the picture is embedded in the spec.
  *
  * @param size the width and height it is drawn at, in pixels of the page; by default its own size.
  * @param smooth whether the browser smooths it when it draws it larger or smaller than it is.
  */
def image(png: Array[Byte], title: String, size: Option[Int] = None, smooth: Boolean = false): Json =
  val url = "data:image/png;base64," + Base64.getEncoder.encodeToString(png)
  // Vega-Lite draws an image mark without a size tiny, so the size is always given
  val picture = ImageIO.read(ByteArrayInputStream(png))
  val width = size.getOrElse(picture.getWidth)
  val height = size.getOrElse(picture.getHeight)
  json"""{
    "title": $title,
    "data": {"values": [{"url": $url}]},
    "mark": {"type": "image", "width": $width, "height": $height, "smooth": $smooth},
    "encoding": {"url": {"field": "url", "type": "nominal"}}
  }"""
