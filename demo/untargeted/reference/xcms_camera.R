# Usage: Rscript xcms_camera.R inputs features.csv
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
suppressPackageStartupMessages({
    library(xcms)
    library(CAMERA)
})
set.seed(42)
samples <- read.csv(file.path(args[1], "samples.csv"), stringsAsFactors = FALSE)
files <- file.path(args[1], samples$file)
stopifnot(all(file.exists(files)), !anyDuplicated(samples$sample_id))
# Simulated centroids have stable masses and no added instrumental noise.
# ViMMS writes a one-count centroid in empty scans. Set the raw noise
# threshold just above that floor when finding regions of interest.
x <- xcmsSet(files, method = "centWave", ppm = 1, peakwidth = c(3, 16),
             prefilter = c(3, 0), snthresh = 0, noise = 1.01,
             firstBaselineCheck = FALSE, mzdiff = -0.001)
sampclass(x) <- factor(samples$condition)
x <- group(x, method = "density", bw = 1.5, mzwid = 0.0005, minfrac = 0.3, minsamp = 1)
# Small drift in this fixture permits grouping directly on acquisition RT.
a <- xsAnnotate(x, polarity = "positive", sample = NA)
a <- groupFWHM(a, perfwhm = 0.6)
a <- findIsotopes(a, ppm = 10, mzabs = 0.001)
# Co-eluting compounds can share a peak shape but vary independently across injections.
a <- groupCorr(a, calcCiS = FALSE, calcCaS = TRUE, cor_exp_th = 0.75, calcIso = TRUE)
a <- findAdducts(a, polarity = "positive", ppm = 10, mzabs = 0.001)
annotation <- getPeaklist(a)
g <- groups(x)
stopifnot(nrow(g) == nrow(annotation),
          isTRUE(all.equal(as.numeric(annotation$mz), as.numeric(g[, "mzmed"]), tolerance = 1e-6)))
# groupval with value="index" selects one measured peak per sample/feature.
index <- groupval(x, method = "medret", value = "index")
rows <- which(!is.na(index) & index > 0, arr.ind = TRUE)
p <- peaks(x)[index[rows], , drop = FALSE]
result <- data.frame(sample_id = samples$sample_id[rows[, 2]],
                     feature_id = sprintf("F%04d", rows[, 1]),
                     mz = p[, "mz"], rt_seconds = p[, "rt"], area = p[, "into"],
                     compound_group_id = annotation$pcgroup[rows[, 1]])
write.csv(result[order(result$sample_id, result$feature_id), ], args[2], row.names = FALSE)
print(sessionInfo())
