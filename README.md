# Bayesian-Linear-Regression-via-Metropolis-Hastings
Bayesian linear regression using the Metropolis Hastings algorithm to estimate posterior distributions of model parameters. Results include 95% credible intervals showing accurate parameter recovery, low uncertainty and strong evidence of a significant negative predictor effect.
**The Objective**
To estimate the posterior distribution of regression coefficients β=(β0,β1) using a Bayesian framework with Markov Chain Monte Carlo sampling
#Running the Metropolis HAstings Algorithm
#Log-Likelihood + Log-Prior 
log_likelihood <- function(beta, X, y, sigma) {
  mu <- X %*% beta
  return(sum(dnorm(y, mean = mu, sd = sigma, log = TRUE)))
}

log_prior <- function(beta) {
  # Normal prior: beta ~ N(0, 10^2)
  return(sum(dnorm(beta, mean = 0, sd = 10, log = TRUE)))
}

log_posterior <- function(beta, X, y, sigma) {
  log_likelihood(beta, X, y, sigma) + log_prior(beta)
}
#Metropolis Hasting with Adaptive proposal
mh_sampler <- function(init_beta, X, y, sigma, n_iter = 10000) {
  
  beta_current <- init_beta
  p <- length(init_beta)
  
  samples <- matrix(NA, nrow = n_iter, ncol = p)
  
  step_size <- 0.1
  accept_count <- 0
  
  for (i in 1:n_iter) {
    
    # Proposal (random walk)
    beta_proposed <- beta_current + rnorm(p, 0, step_size)
    
    # Log acceptance ratio
    log_alpha <- log_posterior(beta_proposed, X, y, sigma) -
      log_posterior(beta_current, X, y, sigma)
    
    # Accept/reject
    if (log(runif(1)) < log_alpha) {
      beta_current <- beta_proposed
      accept_count <- accept_count + 1
    }
    
    samples[i, ] <- beta_current
    
    # Adaptive tuning (every 100 iterations)
    if (i %% 100 == 0) {
      acc_rate <- accept_count / 100
      
      if (acc_rate < 0.2) step_size <- step_size * 0.8
      if (acc_rate > 0.5) step_size <- step_size * 1.2
      
      accept_count <- 0
    }
  }
  
  return(list(samples = samples, step_size = step_size))
}
##Running the model
set.seed(123)

n <- 100
X <- cbind(1, rnorm(n))
beta_true <- c(2, -1.5)
y <- X %*% beta_true + rnorm(n, 0, 1)

result <- mh_sampler(
  init_beta = c(0, 0),
  X = X,
  y = y,
  sigma = 1,
  n_iter = 10000
)

samples <- result$samples
#Diagnostics
#A) Tracing the plots
plot(samples[,1], type = "l", main = "Trace Plot: Beta 0")
plot(samples[,2], type = "l", main = "Trace Plot: Beta 1")
#Posterior Distributions
hist(samples[,1], breaks = 30, main = "Posterior Beta 0")
hist(samples[,2], breaks = 30, main = "Posterior Beta 1")
#Autocorrelation
acf(samples[,1], main = "ACF Beta 0")
acf(samples[,2], main = "ACF Beta 1")
#Burn in+ Thinning
burn_in <- 2000
thinned_samples <- samples[seq(burn_in, nrow(samples), by = 5), ]
#Posterior Summary
apply(thinned_samples, 2, mean)
apply(thinned_samples, 2, sd)
#Credible Intervals
quantile(thinned_samples[,1], c(0.025, 0.975))
quantile(thinned_samples[,2], c(0.025, 0.975))
**The Posterior Estimates**
The Estimated values are very close to true parameters that indicates correct likelihood specification and a proper functioning of the MCMC sampler.
| Parameter   | Posterior Mean | Posterior SD |
| ----------- | -------------- | ------------ |
| ( \beta_0 ) | 1.895          | 0.101        |
| ( \beta_1 ) | -1.551         | 0.109        |

**Credible Intervals**
Given the observed data and model assumptions, there is a 95% probability that the true parameter lies within the interval.
| Parameter               | 2.5% Quantile | 97.5% Quantile | Interpretation            |
| ----------------------- | ------------- | -------------- | ------------------------- |
| ( \beta_0 ) (Intercept) | 1.697         | 2.086          | Likely range of intercept |
| ( \beta_1 ) (Slope)     | -1.760        | -1.333         | Likely range of slope     |

**Trace plots **
<img width="531" height="308" alt="image" src="https://github.com/user-attachments/assets/b51c4b90-c012-458b-b78c-895229176c83" />
<img width="531" height="308" alt="image" src="https://github.com/user-attachments/assets/11cc6b7f-974a-4218-8db8-4b9ffd321b55" />
**Posterior Distributions**
<img width="531" height="308" alt="image" src="https://github.com/user-attachments/assets/2243ae8b-a2f8-4cc2-8f16-91a676897a6b" />
<img width="531" height="308" alt="image" src="https://github.com/user-attachments/assets/699bea4c-8ec1-41b2-9b26-07524caca712" />
**Autocorrelation Plots**
<img width="531" height="308" alt="image" src="https://github.com/user-attachments/assets/5f7e85ac-9fd6-47e9-ab29-a1672732bd60" />
<img width="531" height="308" alt="image" src="https://github.com/user-attachments/assets/b429261d-6072-4ac3-bc60-eed5bf0fbe1e" />
**Key Insights**
The model converged successfully as shown by stable and well-mixed trace plots with no visible drift. The parameters were accurately recovered with posterior estimates close to the true values and within the 95% credible intervals. Additionally, the predictor exhibits a strong negative effect as its credible interval lies entirely below zero.








