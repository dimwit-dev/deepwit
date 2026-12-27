package deepwit.examples.variationalAutoencoder

import dimwit.*
import io.github.quafadas.plots.SetupVegaBrowser.{*, given}
import deepwit.examples.conversions.ImageConversions.toPng
import deepwit.examples.plotting.{image, vegaLiteSchema}

import deepwit.checkpointing.TensorTreeCheckpointer
import deepwit.examples.dataset.MNISTLoader
import MNISTLoader.TestSample

@main
def eval(): Unit =

  val runRoot = "out/VariationalAutoencoder"
  val checkpointer = TensorTreeCheckpointer.latestIn(runRoot).getOrElse(sys.error(s"Nothing to load: $runRoot holds no run yet. Train first."))
  val iterations = checkpointer.iterations
  require(iterations.nonEmpty, s"No checkpoint to render in ${checkpointer.rootPath}.")
  println(s"Loading checkpoints from: ${checkpointer.rootPath}, steps ${iterations.mkString(", ")}")

  val originals = MNISTLoader.createTestDataset().get.images(Axis[TestSample].at(0 until 64))

  // Fixed once for the whole rendering, so every checkpoint is judged on the same draws and the
  // panels differ by what was learned rather than by what was sampled.
  val (reconstructionKey, generationKey) = Key(0).splitToTuple(2)
  val reconstructionKeys = reconstructionKey.splitToTensor(Axis[TestSample] -> 64)

  val originalsImgPanel = toImgPanel(originals)
  val rows = iterations.map: step =>
    val model = VariationalAutoencoder(checkpointer.load[TrainState](step).get.params)
    val reconstructions = zipvmap(Axis[TestSample])(originals, reconstructionKeys): (sample, key) =>
      model.reconstruct(sample.flatten, key.item)
    val generations = generationKey.splitvmap(Axis[TestSample] -> 64)(model.generate)
    json"""{"hconcat": [
      ${image(toPng(originalsImgPanel), "Originals")},
      ${image(toPng(toImgPanel(toDigits(reconstructions))), f"Reconstruction after $step steps")},
      ${image(toPng(toImgPanel(toDigits(generations))), f"Drawn from the prior after $step steps")}
    ]}"""
  json"""{"$$schema": $vegaLiteSchema, "vconcat": $rows}""".plot()

/** Reads a flat row of pixels back as the 28x28 image it stands for. */
private def toDigits(pixels: Tensor2[TestSample, ReconstructedPixel, Float32]): Tensor3[TestSample, Height, Width, Float32] =
  pixels.unflatten(Axis[Height |*| Width], Shape2(Axis[Height] -> 28, Axis[Width] -> 28))

/** Lays 64 samples out as an 8x8 tiling of the digits, so a whole batch reads as one image. */
private def toImgPanel(tensor: Tensor3[TestSample, Height, Width, Float32]): Tensor2[Prime[Height] |*| Height, Prime[Width] |*| Width, UInt8] =
  tensor
    .unflatten(Axis[TestSample], Shape(Axis[Prime[Height]] -> 8, Axis[Prime[Width]] -> 8))
    .flatten((Axis[Prime[Height]], Axis[Height]))
    .flatten((Axis[Prime[Width]], Axis[Width]))
    .clip(0f, 1f)
    .scale(255f)
    .asInt(VType[UInt8])
