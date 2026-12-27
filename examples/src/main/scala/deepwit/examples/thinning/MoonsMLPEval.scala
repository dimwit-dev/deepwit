package deepwit.examples.thinning

import dimwit.*

import deepwit.examples.dataset.TwoMoons
import deepwit.examples.dataset.TwoMoons.{Feature, Output}
import dimwit.conversions.*
import io.github.quafadas.plots.SetupVegaBrowser.{*, given}
import deepwit.examples.conversions.ImageConversions.toPng
import deepwit.examples.plotting.{image, vegaLiteSchema}

import deepwit.activation.softmax
import deepwit.checkpointing.TensorTreeCheckpointer

/** Thins at inference, where most libraries switch their dropout off.
  *
  * `params.thin(probability, key)` is another parameter set, and a key names which one. Asking a
  * hundred of the resulting models the same question and looking at how much they disagree is all
  * Monte Carlo dropout is — here drawn over the whole plane at once.
  *
  * The moons themselves are covered in training data, so the thinned models agree there. Between and
  * beyond them there is nothing to have pinned the model down, and they come apart.
  */
@main
def eval(): Unit =

  val numSamples = 400
  val noiseScale = 0.15f

  val thinningProbability = 0.2f
  val numDraws = 100
  val gridSize = 300
  val tilesPerSide = 10

  val runRoot = "out/MoonsMLP"
  val checkpointer = TensorTreeCheckpointer.latestIn(runRoot).getOrElse(sys.error(s"Nothing to load: $runRoot holds no run yet. Train first."))
  val iteration = checkpointer.iterations.lastOption
  require(iteration.nonEmpty, s"No checkpoint to render in ${checkpointer.rootPath}.")

  val state = checkpointer.loadLatest[TrainState].get
  println(f"Loaded ${checkpointer.rootPath} after ${iteration.get} steps, at cost ${state.lastCost.item}%.6f.")

  val rowExtent = Axis[Row] -> gridSize
  val columnExtent = Axis[Column] -> gridSize
  val grid = Shape(rowExtent, columnExtent)
  val coordinates = TwoMoons.grid(rowExtent, columnExtent, lowerLeft = (-2f, -1.5f), upperRight = (3f, 2f))

  // The model knows nothing of any of this, so one traced graph serves the deployed parameters
  // and every thinning of them alike.
  val sweep = jit: (params: MoonsMLP.Params) =>
    coordinates
      .vmap(Axis[Row]):
        _.vmap(Axis[Column]): point =>
          softmax(MoonsMLP(params).logits(point)).select(Axis[Output].at(1))

  val deployed = sweep(state.params)
  val draws = Key(7).split(numDraws).toList.map(key => sweep(state.params.thin(thinningProbability, key)))
  val ensemble = stack(draws, Axis[Draw])
  val disagreement = ensemble.std(Axis[Draw])

  println(f"Disagreement over the window: mean ${disagreement.mean.item}%.4f, at most ${disagreement.max.item}%.4f of a possible $mostTwoModelsCanDiffer%.1f.")

  json"""{
    "$$schema": $vegaLiteSchema,
    "hconcat": [
      ${trainingPlot(TwoMoons.sampleFix(numSamples, noiseScale))},
      ${probabilityPlot(deployed, "Stored parameters\n(unthinned)")},
      ${probabilityPlot(ensemble.mean(Axis[Draw]), f"Mean of $numDraws thinned models")},
      ${disagreementPlot(disagreement, f"Disagreement across $numDraws thinnings\n(predictive standard deviation)")},
      ${probabilityPlot(tiled(draws.map(shrunk(_, tilesPerSide)), tilesPerSide), f"Each of the $numDraws thinned models")}
    ]
  }""".plot()

private def trainingPlot(dataset: TwoMoons.Dataset): Json =
  val points = (x = dataset.features(Axis[Feature].at(0)), y = dataset.features(Axis[Feature].at(1)), moon = dataset.labels).toRows
  json"""{
    "title": "The data the model was fitted to",
    "data": {"values": $points},
    "mark": {"type": "circle", "size": 18},
    "encoding": {
      "x": {"field": "x", "type": "quantitative", "title": "x"},
      "y": {"field": "y", "type": "quantitative", "title": "y"},
      "color": {"field": "moon", "type": "nominal", "scale": {"scheme": "tableau10"}}
    }
  }"""

private def probabilityPlot[R: Label, C: Label](field: Tensor2[R, C, Float32], title: String): Json = fieldPlot(field, title, moonColours)

private def disagreementPlot[R: Label, C: Label](field: Tensor2[R, C, Float32], title: String): Json = fieldPlot(field, title, difference => agreementColours(difference / mostTwoModelsCanDiffer))

private def fieldPlot[R: Label, C: Label](field: Tensor2[R, C, Float32], title: String, colours: Float => Colour): Json =
  image(toPng(painted(field, colours)), title, size = Some(panelSize), smooth = true)

private def painted[R: Label, C: Label](field: Tensor2[R, C, Float32], colours: Float => Colour): Tensor3[R, C, Channel, UInt8] =
  val rows = field.shape(Axis[R])
  val columns = field.shape(Axis[C])
  val values = field.toArray
  // Written as bytes and read back as UInt8, so intensities above 127 keep their bit pattern.
  val pixels = new Array[Byte](rows * columns * 3)
  for row <- 0 until rows; column <- 0 until columns do
    val (red, green, blue) = colours(values(row)(column))
    val at = (row * columns + column) * 3
    pixels(at) = red.toByte
    pixels(at + 1) = green.toByte
    pixels(at + 2) = blue.toByte
  Tensor(Shape(Axis[R] -> rows, Axis[C] -> columns, Axis[Channel] -> 3), VType[UInt8]).fromArray(pixels)

private def shrunk(field: Tensor2[Row, Column, Float32], factor: Int): Tensor2[Row, Column, Float32] =
  def kept(extent: Int) = (0 until extent by factor).toIndexedSeq
  field
    .select(Axis[Row].at(kept(field.shape(Axis[Row]))))
    .select(Axis[Column].at(kept(field.shape(Axis[Column]))))

/** Lays the fields out as a `perSide` x `perSide` tiling, as one field over a larger plane.
  *
  * The axis they are stacked along is unflattened into a pair of axes, each flattened together with the
  * grid axis beside it, so the tiles meet exactly: the gaps a plotting library leaves between separate
  * panels never exist to be closed.
  */
private def tiled(fields: Seq[Tensor2[Row, Column, Float32]], perSide: Int): Tensor2[Prime[Row] |*| Row, Prime[Column] |*| Column, Float32] =
  require(fields.size == perSide * perSide, s"A $perSide x $perSide tiling needs ${perSide * perSide} fields, but was given ${fields.size}.")
  stack(fields, Axis[Draw])
    .unflatten(Axis[Draw], Shape(Axis[Prime[Row]] -> perSide, Axis[Prime[Column]] -> perSide))
    .flatten((Axis[Prime[Row]], Axis[Row]))
    .flatten((Axis[Prime[Column]], Axis[Column]))

private type Colour = (Int, Int, Int)

private val moonColours: Float => Colour = ramp((49, 88, 145), (247, 245, 240), (200, 96, 32))
private val agreementColours: Float => Colour = ramp((12, 8, 30), (155, 40, 90), (250, 235, 160))

private def ramp(low: Colour, middle: Colour, high: Colour)(value: Float): Colour =
  val clamped = math.min(1f, math.max(0f, value))
  if clamped < 0.5f then between(low, middle, clamped * 2f)
  else between(middle, high, (clamped - 0.5f) * 2f)

private def between(from: Colour, to: Colour, at: Float): Colour =
  def mix(a: Int, b: Int) = math.round(a + (b - a) * at)
  (mix(from._1, to._1), mix(from._2, to._2), mix(from._3, to._3))

/** Two models can differ by at most a half in the probability they give one point. */
private val mostTwoModelsCanDiffer = 0.5f

private val panelSize = 200
