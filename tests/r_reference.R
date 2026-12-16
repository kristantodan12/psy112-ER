# R script that produced the reference values in r_reference.json.
# Run it from book/Seminar with R, lavaan and MatchIt installed; it writes
# CSV files into r_reference_out/, which were then collected into the JSON file.
# (lavaan 0.6.17, MatchIt 4.5.5, R 4.3.3)
suppressMessages(library(lavaan))
out <- "r_reference_out/"
run <- function(name, model, data, fun=sem, ...) {
  fit <- fun(model, data=data, ...)
  sink(paste0(out, name, ".txt")); print(summary(fit, fit.measures=TRUE, standardized=TRUE)); sink()
  pe <- parameterEstimates(fit, standardized=TRUE)
  write.csv(pe, paste0(out, name, "_pe.csv"), row.names=FALSE)
  fm <- fitMeasures(fit)
  write.csv(data.frame(name=names(fm), value=as.numeric(fm)), paste0(out, name, "_fm.csv"), row.names=FALSE)
  fit
}
dep <- read.csv("MLM_and_CSM/Datasets/depression.csv")
csm <- '
ph_change =~ 1*post
post ~ 1*pre
post ~~ 0*post
post ~ 0 * 1 
ph_change ~ 1 
pre ~ 1
ph_change ~~ pre
'
run("csm1", csm, dep, meanstructure=TRUE)
run("csm2", paste(csm, "pre ~ group\nph_change ~ group\n"), dep, meanstructure=TRUE)
run("csm3", paste(csm, "pre ~ group\nph_change ~ group\nph_change ~ EM\npre ~ EM\n"), dep, meanstructure=TRUE)
anx <- read.csv("LSCM_and_GCM/Datasets/anx.csv")
run("gcm1", 'Iw =~ 1*t1 + 1*t2 + 1*t3 + 1*t4
Sw =~ 0*t1 + 1*t2 + 2*t3 + 3*t4', anx, growth)
run("gcm2", 'Iw =~ 1*t1 + 1*t2 + 1*t3 + 1*t4
Sw =~ 0*t1 + NA*t2 + NA*t3 + 3*t4', anx, growth)
run("gcm3", 'Iw =~ 1*t1 + 1*t2 + 1*t3 + 1*t4
Sw =~ 0*t1 + 1*t2 + 2*t3 + 3*t4
Sw2 =~ 0*t1 + 1*t2 + 4*t3 + 9*t4', anx, growth)
run("gcm4", 'Iw =~ 1*t1 + 1*t2 + 1*t3 + 1*t4
Sw =~ 0*t1 + 1*t2 + 2*t3 + 3*t4
Iw ~ ES
Sw ~ ES', anx, growth)
fp <- read.csv("LSCM_and_GCM/Datasets/fairplayer.csv")
l1 <- '
emp1 =~ sEM01at1 + sEM02at1 + sEM03at1  
emp2 =~ sEM01at2 + sEM02at2 + sEM03at2 
change =~ 1*emp2
emp2 ~ 1*emp1
emp2 ~~ 0 * emp2  
sEM01at2 ~ 0*1
sEM01at1 ~ 0*1
change ~ 1 
emp1 ~ 1
change ~~ emp1
'
run("lcsm1", l1, fp, meanstructure=TRUE)
l2 <- '
emp1 =~ a*sEM01at1 + b*sEM02at1 + c*sEM03at1 
emp2 =~ a*sEM01at2 + b*sEM02at2 + c*sEM03at2 
change =~ 1*emp2
emp2 ~ 1*emp1
emp2 ~~ 0 * emp2  
sEM01at2 ~ 0*1
sEM01at1 ~ 0*1
change ~ 1 
emp1 ~ 1
change ~~ emp1
sEM01at1 ~~ sEM01at2
sEM02at1 ~~ sEM02at2
sEM03at1 ~~ sEM03at2
'
run("lcsm2", l2, fp, meanstructure=TRUE)
bull <- rbind(fp[fp$IGL==0 & fp$IGS==0,], fp[fp$IGL==1,]); bull$group <- bull$IGL
mg <- '
emp1 =~ sEM01at1 + sEM02at1 + sEM03at1 +
tEM01at1 + tEM02at1 + tEM03at1
emp2 =~ sEM01at2 + sEM02at2 + sEM03at2 + 
tEM01at2 + tEM02at2 + tEM03at2 
change =~ 1*emp2
emp2 ~ 1*emp1
emp2 ~~ 0 * emp2  
sEM01at2 ~ 0*1
sEM01at1 ~ 0*1
change ~ 1 
emp1 ~ 1
change ~~ emp1
Tea1 =~ tEM01at1 + tEM02at1 + tEM03at1 
Tea2 =~ tEM01at2 + tEM02at2 + tEM03at2 
tch =~ 1*Tea2
Tea2 ~ 1*Tea1
Tea2 ~~ 0 * Tea2  
tEM01at1 ~ 0*1
tEM01at2 ~ 0*1
tch ~ 1 
tch ~~ Tea1
Tea1 ~ 0*1
Tea2 ~ 0*1
Tea1 ~~ 0* emp1
Tea1 ~~ 0* change
change ~~ 0* tch
emp1 ~~ 0*tch
sEM02at1 ~~ sEM02at2
sEM03at1 ~~ sEM03at2
tEM02at1 ~~ tEM02at2
tEM03at1 ~~ tEM03at2
'
run("mg", mg, bull, meanstructure=TRUE, group="group")
eff <- read.csv("EffectLiteR/Datasets/sophonet_data_simulated.csv")
cf <- "
  eta =~ lsas.a.t2 + lsas.v.t2
  xi1 =~ lsas.a.t1 + lsas.v.t1
  xi2 =~ bdi.t1.i1 + bdi.t1.i2 + bdi.t1.i3
  xi3 =~ ecr.anx.t1.i1 + ecr.anx.t1.i2 + ecr.anx.t1.i3
  xi4 =~ ecr.avoi.t1.i1 + ecr.avoi.t1.i2 + ecr.avoi.t1.i3
  xi5 =~ tpq.ha.i1 + tpq.ha.i2 + tpq.ha.i3
"
f <- run("cfa", cf, eff, cfa)
write.csv(lavPredict(f, type="lv"), paste0(out,"cfa_scores.csv"), row.names=FALSE)
au <- read.csv("PSM/Datasets/au_data.csv")
for (r in 1:2) {
  m <- matchit(group ~ age + b_sex + f_inte, data = au, method = "nearest", distance = "glm", ratio = r)
  s <- summary(m)
  write.csv(s$sum.all, paste0(out, "match", r, "_all.csv")); write.csv(s$sum.matched, paste0(out, "match", r, "_matched.csv"))
  write.csv(match.data(m), paste0(out, "match", r, "_data.csv"), row.names=FALSE)
  write.csv(m$match.matrix, paste0(out, "match", r, "_mm.csv"))
}
