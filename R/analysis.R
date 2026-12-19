# Predicting Term Deposit Subscriptions: KNN vs. SVM
# Reproduces the analysis in report/banking-project.qmd and writes held-out test metrics.
# Run from the repository root:  Rscript R/analysis.R
suppressPackageStartupMessages({
  library(class)
  library(e1071)
  library(caret)
  library(ggplot2)
  library(corrplot)
})

dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

# ---- Data and preprocessing --------------------------------------------------------------
bank_full <- read.csv("data/bank-full.csv", sep = ";", stringsAsFactors = FALSE)
bank_full[bank_full == "unknown"] <- NA
bank_clean <- na.omit(bank_full)   # 45,211 -> 7,842 rows (mostly clients with a previous campaign outcome)

# Frequency-encode multi-level categorical variables
categorical_vars <- names(bank_clean)[sapply(bank_clean, is.character) &
                                       !(names(bank_clean) %in% c("housing", "loan", "default", "y"))]
for (v in categorical_vars) {
  freq <- table(bank_clean[[v]]) / nrow(bank_clean)
  bank_clean[[v]] <- as.numeric(freq[bank_clean[[v]]])
}

# Binary variables to 0/1
binary_vars <- c("housing", "loan", "default", "y")
bank_clean[binary_vars] <- lapply(bank_clean[binary_vars], function(x) ifelse(x == "yes", 1, 0))

# Standardize the remaining numeric variables
numeric_vars <- setdiff(names(bank_clean), binary_vars)
bank_clean[numeric_vars] <- scale(bank_clean[numeric_vars])

cat(sprintf("Rows after cleaning: %d | subscription rate: %.1f%%\n",
            nrow(bank_clean), 100 * mean(bank_clean$y)))

# ---- Stratified 80/20 split ------------------------------------------------------------
set.seed(123)
train_index <- createDataPartition(bank_clean$y, p = 0.8, list = FALSE)
train_data <- bank_clean[train_index, ]
test_data  <- bank_clean[-train_index, ]
train_data$y <- factor(train_data$y, levels = c(0, 1))
test_data$y  <- factor(test_data$y,  levels = c(0, 1))
train_x <- train_data[, names(train_data) != "y"]
test_x  <- test_data[,  names(test_data)  != "y"]

png("figures/feature_correlations.png", width = 1600, height = 1600, res = 200)
corrplot(cor(train_x), method = "color", tl.col = "black", tl.cex = 0.8,
         title = "Feature correlations (training set)", mar = c(0, 0, 1, 0))
invisible(dev.off())

# ---- Metrics ----------------------------------------------------------------------------
# Positive class = 1 ("subscribed"), the class the bank wants to find.
metrics <- function(pred, truth, model) {
  pred <- factor(pred, levels = c(0, 1))
  tp <- sum(pred == 1 & truth == 1); fp <- sum(pred == 1 & truth == 0)
  fn <- sum(pred == 0 & truth == 1); tn <- sum(pred == 0 & truth == 0)
  precision <- tp / (tp + fp); recall <- tp / (tp + fn)
  data.frame(model = model, accuracy = (tp + tn) / length(truth),
             precision = precision, recall = recall,
             f1 = 2 * precision * recall / (precision + recall),
             tp = tp, fp = fp, fn = fn, tn = tn)
}

# ---- KNN --------------------------------------------------------------------------------
# k chosen by 10-fold cross-validation on the training set
set.seed(123)
folds <- createFolds(train_data$y, k = 10)
cv_acc <- sapply(1:20, function(k) {
  mean(sapply(folds, function(idx) {
    p <- knn(train_x[-idx, ], train_x[idx, ], cl = train_data$y[-idx], k = k)
    mean(p == train_data$y[idx])
  }))
})
best_k <- which.max(cv_acc)
cat("KNN: best k (10-fold CV) =", best_k, "\n")
knn_pred <- knn(train_x, test_x, cl = train_data$y, k = best_k)

# ---- SVM (linear and RBF), tuned by 10-fold CV on the training set ----------------------
set.seed(123)
tune_lin <- tune(svm, y ~ ., data = train_data, kernel = "linear",
                 ranges = list(cost = c(0.001, 0.01, 0.1, 1, 5, 10)))
svm_lin <- svm(y ~ ., data = train_data, kernel = "linear",
               cost = tune_lin$best.parameters$cost)
cat("Linear SVM: best cost =", tune_lin$best.parameters$cost, "\n")

set.seed(123)
tune_rbf <- tune(svm, y ~ ., data = train_data, kernel = "radial",
                 ranges = list(cost = c(0.1, 1, 10), gamma = c(0.01, 0.1, 1)))
svm_rbf <- svm(y ~ ., data = train_data, kernel = "radial",
               cost = tune_rbf$best.parameters$cost, gamma = tune_rbf$best.parameters$gamma)
cat("RBF SVM: best cost =", tune_rbf$best.parameters$cost,
    "| best gamma =", tune_rbf$best.parameters$gamma, "\n")

# ---- Held-out test results --------------------------------------------------------------
results <- rbind(
  metrics(rep(0, nrow(test_data)), test_data$y, "Baseline (predict no one subscribes)"),
  metrics(knn_pred, test_data$y, sprintf("KNN (k = %d)", best_k)),
  metrics(predict(svm_lin, test_data), test_data$y, "SVM (linear)"),
  metrics(predict(svm_rbf, test_data), test_data$y, "SVM (RBF)")
)
write.csv(results, "results/test_metrics.csv", row.names = FALSE)
cat("\nHeld-out test set (n =", nrow(test_data), "), positive class = subscribed:\n")
print(format(results, digits = 3), row.names = FALSE)

# ---- Decision boundary on two features (illustration only) ------------------------------
svm_2d <- svm(y ~ balance + duration, data = train_data, kernel = "radial",
              cost = tune_rbf$best.parameters$cost, gamma = tune_rbf$best.parameters$gamma)
grid <- expand.grid(
  balance  = seq(min(train_data$balance),  quantile(train_data$balance, 0.99),  length.out = 200),
  duration = seq(min(train_data$duration), quantile(train_data$duration, 0.99), length.out = 200))
grid$pred <- predict(svm_2d, grid)
p <- ggplot() +
  geom_raster(data = grid, aes(balance, duration, fill = pred), alpha = 0.3) +
  geom_point(data = subset(train_data, balance <= max(grid$balance) & duration <= max(grid$duration)),
             aes(balance, duration, color = y), size = 0.6, alpha = 0.6) +
  scale_fill_manual(values = c("0" = "grey70", "1" = "steelblue"), labels = c("no", "yes"), name = "Predicted") +
  scale_color_manual(values = c("0" = "grey30", "1" = "darkorange"), labels = c("no", "yes"), name = "Subscribed") +
  labs(title = "RBF SVM decision boundary on two standardized features",
       x = "Account balance (standardized)", y = "Last-call duration (standardized)") +
  theme_minimal()
ggsave("figures/svm_decision_boundary.png", p, width = 7, height = 5, dpi = 200)
