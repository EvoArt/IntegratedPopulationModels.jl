# Reference log-likelihood of the Badia-Boher et al. (2026) peregrine integrated model at fixed
# parameters: the authors' dmslik3 (marginalized multistate likelihood) ported to plain R, the
# dynamic occupancy likelihood with kappa, and unknown recruitment territories summed out uniformly.
args <- commandArgs(TRUE); load(args[1]); d <- data_peregrine
ch <- d$ch; f <- d$f; z <- d$z; eo <- d$eo; arab <- as.matrix(d$arable)
nyears <- ncol(ch); nterr <- nrow(z); nind <- nrow(ch); ns <- 5
ilogit <- function(x) 1 / (1 + exp(-x)); logit <- function(p) log(p / (1 - p))
s <- 0.4; p <- c(0.3, 0.6); r <- 0.2; beta <- c(1.2, -0.3, 0.1)
eps <- seq(-0.2, 0.2, length.out = nyears - 1); psi1 <- 0.1
g <- seq(0.05, 0.3, length.out = nyears - 1); kappa <- 2
sb <- matrix(0, nterr, nyears - 1)
for (i in 1:nterr) for (t in 1:(nyears - 1)) sb[i, t] <- ilogit(beta[1] + eps[t] + beta[2] * eo[i] + beta[3] * arab[i, t])
# occupancy
llocc <- 0
for (i in 1:nterr) {
  llocc <- llocc + dbinom(z[i, 1], 1, psi1, log = TRUE)
  for (t in 2:nyears) {
    pers <- ilogit(logit(sb[i, t - 1] + (1 - sb[i, t - 1]) * g[t - 1]) + log(kappa))
    llocc <- llocc + dbinom(z[i, t], 1, z[i, t - 1] * pers + (1 - z[i, t - 1]) * g[t - 1], log = TRUE)
  }
}
dmslik3 <- function(x, sumf, nint, ps, po) {
  zeta <- matrix(NA, nint + 1, ns); zeta[sumf, ] <- 0; zeta[sumf, x[sumf]] <- 1
  if (sumf <= nint) for (t in sumf:nint) for (k in 1:ns) zeta[t + 1, k] <- sum(zeta[t, ] * ps[, k, t]) * po[k, x[t + 1], t]
  sum(zeta[nint + 1, ])
}
mats <- function(site) {
  ps <- array(0, c(ns, ns, nyears - 1)); po <- array(0, c(ns, ns, nyears - 1))
  for (t in 1:(nyears - 1)) {
    b <- sb[site, t]
    ps[1, 2, t] <- s; ps[1, 4, t] <- 1 - s; ps[2, 3, t] <- b; ps[2, 4, t] <- 1 - b
    ps[3, 3, t] <- b; ps[3, 4, t] <- 1 - b; ps[4, 5, t] <- 1; ps[5, 5, t] <- 1
    po[1, 5, t] <- 1; po[2, 2, t] <- p[1]; po[2, 5, t] <- 1 - p[1]; po[3, 3, t] <- p[2]; po[3, 5, t] <- 1 - p[2]
    po[4, 4, t] <- r; po[4, 5, t] <- 1 - r; po[5, 5, t] <- 1
  }
  list(ps = ps, po = po)
}
M <- lapply(1:nterr, mats)
lik_at <- function(i, site) dmslik3(ch[i, ], f[i], nyears - 1, M[[site]]$ps, M[[site]]$po)
llcmr <- 0
for (i in 1:nind) {
  if (!is.na(d$recvec[i])) llcmr <- llcmr + log(lik_at(i, d$recvec[i]))
  else llcmr <- llcmr + log(mean(sapply(1:nterr, function(site) lik_at(i, site))))
}
cat(sprintf("occupancy %.10f\ncmr %.10f\n", llocc, llcmr), file = args[2])
cat(sprintf("occupancy %.10f\ncmr %.10f\n", llocc, llcmr))
