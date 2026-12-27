package deepwit.examples.mnistClassification

import deepwit.checkpointing.TensorTreeCheckpointer
import deepwit.examples.dataset.MNISTLoader

import dimwit.*
import io.github.quafadas.plots.SetupVegaBrowser.{*, given}
import deepwit.examples.conversions.ImageConversions.toPng
import deepwit.examples.plotting.{image, vegaLiteSchema}

@main
def eval(): Unit =

  val runRoot = "out/MNistCNN"
  val checkpointer = TensorTreeCheckpointer.latestIn(runRoot).getOrElse(sys.error(s"Nothing to load: $runRoot holds no run yet. Train first."))
  val step = checkpointer.iterations.lastOption
  require(step.nonEmpty, s"No checkpoint to render in ${checkpointer.rootPath}.")
  println(s"Loading checkpoints from: ${checkpointer.rootPath}, reading the newest at step ${step.get}")

  val testDataset = MNISTLoader.createTestDataset().get
  val model = MNistCNN(checkpointer.loadLatest[TrainState].get.params)

  val imgGroups = testDataset.images.unstack(Axis[TestSample]).take(640).grouped(64).toList
  val labelGroups = testDataset.labels.unstack(Axis[TestSample]).take(640).grouped(64).toList

  // Each group of 64 digits an 8x8 grid: rows of eight, one under the other.
  val gridRows = imgGroups.zip(labelGroups).flatMap: (imgs, labels) =>
    val imgsPlots = imgs.zip(labels).map: (img, label) =>
      val imgToPlot = (img.clip(0f, 1f) *! 255f).asInt(VType[UInt8])
      val prediction = model.logits(img).argmax(Axis[Output])
      image(toPng(imgToPlot), f"T: $label, P: $prediction")
    imgsPlots.grouped(8).map(row => json"""{"hconcat": $row}""")
  json"""{"$$schema": $vegaLiteSchema, "vconcat": $gridRows}""".plot()
