package deepwit.examples.autoencoder

import deepwit.checkpointing.TensorTreeCheckpointer
import deepwit.examples.dataset.MNISTLoader
import MNISTLoader.TestSample

import dimwit.*
import io.github.quafadas.plots.SetupVegaBrowser.{*, given}
import deepwit.examples.conversions.ImageConversions.toPng
import deepwit.examples.plotting.{image, vegaLiteSchema}

@main
def eval(): Unit =

  val runRoot = "out/AutoEncoder"
  val checkpointer = TensorTreeCheckpointer.latestIn(runRoot).getOrElse(sys.error(s"Nothing to load: $runRoot holds no run yet. Train first."))
  val iterations = checkpointer.iterations
  require(iterations.nonEmpty, s"No checkpoint to render in ${checkpointer.rootPath}.")
  println(s"Loading checkpoints from: ${checkpointer.rootPath}, steps ${iterations.mkString(", ")}")

  val originals = MNISTLoader.createTestDataset().get.images(Axis[TestSample].at(0 until 64))

  val originalsImgPanel = toImgPanel(originals)
  val rows = iterations.map: step =>
    val model = Autoencoder(checkpointer.load[TrainState](step).get.params)
    val reconstruct = originals
      .vmap(Axis[TestSample])(sample => model.reconstruct(sample.flatten))
      .unflatten(Axis[Height |*| Width], Shape2(Axis[Height] -> 28, Axis[Width] -> 28))
    val reconstructionImgPanel = toImgPanel(reconstruct)
    json"""{"hconcat": [
      ${image(toPng(originalsImgPanel), "Originals")},
      ${image(toPng(reconstructionImgPanel), f"Reconstruction after $step steps")}
    ]}"""
  json"""{"$$schema": $vegaLiteSchema, "vconcat": $rows}""".plot()

/** Lays 64 samples out as an 8x8 tiling of the digits, so a whole batch reads as one image. */
private def toImgPanel(tensor: Tensor3[TestSample, Height, Width, Float32]): Tensor2[Prime[Height] |*| Height, Prime[Width] |*| Width, UInt8] =
  tensor
    .unflatten(Axis[TestSample], Shape(Axis[Prime[Height]] -> 8, Axis[Prime[Width]] -> 8))
    .flatten((Axis[Prime[Height]], Axis[Height]))
    .flatten((Axis[Prime[Width]], Axis[Width]))
    .clip(0f, 1f)
    .scale(255f)
    .asInt(VType[UInt8])
