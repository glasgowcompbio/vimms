# XCMS and CAMERA receive acquisition files and condition labels only.
args <- commandArgs(TRUE)
if (args[1] == "markers") {
    load(args[2])
    write.csv(pos.markers, args[3], row.names=FALSE)
    quit(status=0L)
}
suppressPackageStartupMessages({library(xcms); library(CAMERA)})
set.seed(42)
action <- args[1]; input <- args[2]; out <- args[3]; profile <- args[4]
apple <- profile == "apple"
pick <- function(files) {
    xcmsSet(files, method="centWave", ppm=if (apple) 20 else 5,
            peakwidth=if (apple) c(3,25) else c(3,30),
            prefilter=if (apple) c(3,10) else c(3,1000),
            noise=if (apple) 1 else 100, snthresh=5, mzdiff=-0.001)
}
if (action == "bounds") {
    p <- as.data.frame(peaks(pick(input)))
    p$feature_id <- sprintf("peak-%d", seq_len(nrow(p)))
    write.csv(p, out, row.names=FALSE)
} else {
    samples <- read.csv(input, stringsAsFactors=FALSE)
    files <- ifelse(startsWith(samples$file, "/"), samples$file, file.path(dirname(input), samples$file))
    x <- pick(files)
    original <- peaks(x)[, c("sample", "mz", "rt", "into"), drop=FALSE]
    sampclass(x) <- factor(samples$condition)
    if (args[5] == "obiwarp") {
        x <- tryCatch(retcor(x, method="obiwarp", profStep=as.numeric(args[6])),
            error=function(e) {
                message("Error in obiwarp alignment: ", conditionMessage(e))
                quit(status=42L)
            })
    }
    x <- group(x, method="density", bw=3, mzwid=if (apple) .015 else .008,
               minfrac=.4, minsamp=2)
    g <- groups(x)
    areas <- groupval(x, value="into", method="medret")
    # groupval indexes the same selected peak for area, measured mass and original apex.
    idx <- groupval(x, value="index", method="medret")
    stopifnot(identical(original[, "mz"], peaks(x)[, "mz"]),
              identical(original[, "sample"], peaks(x)[, "sample"]),
              identical(original[, "into"], peaks(x)[, "into"]))
    idx[is.na(idx) | idx <= 0] <- NA_integer_
    peak_column <- function(field) matrix(original[, field][idx], nrow=nrow(g))
    stopifnot(isTRUE(all.equal(unname(areas), peak_column("into"), check.attributes=FALSE)))
    raw_rt <- peak_column("rt")
    raw_mz <- peak_column("mz")
    colnames(areas) <- samples$sample_id
    colnames(raw_rt) <- paste0("rt__", samples$sample_id)
    colnames(raw_mz) <- paste0("mz__", samples$sample_id)
    a <- groupFWHM(xsAnnotate(x, polarity="positive", sample=NA), perfwhm=.6)
    shape <- getPeaklist(groupCorr(a, calcCiS=TRUE, calcCaS=FALSE, cor_eic_th=.75))
    abundance <- getPeaklist(groupCorr(a, calcCiS=FALSE, calcCaS=TRUE, cor_exp_th=.75))
    stopifnot(nrow(shape)==nrow(g), nrow(abundance)==nrow(g),
              max(abs(shape$mz-g[,"mzmed"])) < 1e-6,
              max(abs(abundance$mz-g[,"mzmed"])) < 1e-6)
    write.csv(data.frame(feature_id=sprintf("F%05d",seq_len(nrow(g))),
        mz=g[,"mzmed"], rt=g[,"rtmed"], shape=shape$pcgroup, abundance=abundance$pcgroup,
        areas, raw_rt, raw_mz, check.names=FALSE), out, row.names=FALSE)
}
print(sessionInfo())
