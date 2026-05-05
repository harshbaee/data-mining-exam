# Name: HARSH PRAJAPATI
# Exercise 2 – Random Forest

# Load library
library(randomForest)

# 1. Read the dataset
data <- read.csv("H:/Data_Mining_Exam/Exam/vote.csv")

# Convert Vote to factor (important for classification)
data$Vote <- as.factor(data$Vote)

# 2. Split into training (60%) and test (40%)
set.seed(42)
n <- nrow(data)
idx <- sample(1:n, size = 0.6 * n)

train <- data[idx, ]
test  <- data[-idx, ]

# 3. Random Forest with default parameters
rf_default <- randomForest(Vote ~ ., data = train)

# 4. Evaluation
pred <- predict(rf_default, test)
conf_mat <- table(pred, test$Vote)
conf_mat

# Accuracy
accuracy <- sum(diag(conf_mat)) / sum(conf_mat)
accuracy

# 5. Try different parameter values
rf_tuned <- randomForest(
  Vote ~ .,
  data = train,
  ntree = 300,   # number of trees
  mtry = 4      # variables tried at each split
)

# Evaluation of tuned Random Forest
pred_tuned <- predict(rf_tuned, test)
conf_mat_tuned <- table(pred_tuned, test$Vote)
conf_mat_tuned

# Accuracy for tuned model
accuracy_tuned <- sum(diag(conf_mat_tuned)) / sum(conf_mat_tuned)
accuracy_tuned

# 6. Variable importance plot
varImpPlot(rf_tuned)


