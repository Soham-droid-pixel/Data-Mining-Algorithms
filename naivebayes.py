import math
from collections import defaultdict

class CategoricalNaiveBayes:
    def __init__(self, laplace_smoothing=1):
        """
        Initialize the classifier.
        Args:
            laplace_smoothing (int): Adds this value to all counts to 
                                     prevent zero-probability issues.
        """
        self.k = laplace_smoothing
        self.class_priors = defaultdict(float)
        self.conditional_probs = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self.classes = set()
        self.feature_values = defaultdict(set)
        self.class_counts = defaultdict(int)

    def fit(self, X_train, y_train):
        """
        Train the Naive Bayes classifier.
        X_train (list of lists): Feature data, e.g., [['Sunny', 'Hot'], ...]
        y_train (list): Class labels, e.g., ['No', 'Yes', ...]
        """
        num_samples = len(y_train)
        num_features = len(X_train[0])
        
        # Get all unique feature values for smoothing
        # (e.g., feature 0 has 'Sunny', 'Overcast', 'Rainy')
        for features in X_train:
            for i in range(num_features):
                self.feature_values[i].add(features[i])
        
        # --- Calculate class counts and priors: P(Class) ---
        for c in y_train:
            self.class_counts[c] += 1
            self.classes.add(c)
            
        for c, count in self.class_counts.items():
            # P(Class) = (Count of Class) / (Total Samples)
            self.class_priors[c] = count / num_samples
            
        # --- Calculate conditional probabilities: P(Feature | Class) ---
        
        # 1. Initialize all counts with smoothing factor 'k'
        for c in self.classes:
            for i in range(num_features):
                for v in self.feature_values[i]:
                    self.conditional_probs[c][i][v] = self.k
        
        # 2. Add observed counts
        for i in range(num_samples):
            features = X_train[i]
            c = y_train[i]
            for feature_index, feature_value in enumerate(features):
                # Add 1 to the count for this specific feature/class combo
                self.conditional_probs[c][feature_index][feature_value] += 1
        
        # 3. Convert counts to probabilities (divide by totals)
        for c in self.classes:
            for i in range(num_features):
                # Denominator = (Total count for this class) + (k * num_unique_values)
                total_class_count = self.class_counts[c]
                num_unique_values = len(self.feature_values[i])
                denominator = total_class_count + (self.k * num_unique_values)
                
                for v, count in self.conditional_probs[c][i].items():
                    # P(Feature=v | Class=c) = (Count(v,c) + k) / (Count(c) + k*V)
                    self.conditional_probs[c][i][v] = count / denominator

    def predict(self, X_test):
        """Predicts the class for a list of new samples."""
        predictions = []
        for features in X_test:
            # Calculate posterior probability for each class
            # We use log probabilities to avoid underflow (multiplying small numbers)
            posteriors = {}
            for c in self.classes:
                # Start with log( P(Class) )
                class_prob = math.log(self.class_priors[c])
                
                # Add log( P(Feature_i | Class) ) for all features
                for i, feature_value in enumerate(features):
                    
                    # Handle cases where a feature value was not in the training data
                    if feature_value not in self.conditional_probs[c][i]:
                        # This part handles unseen values using only Laplace smoothing
                        total_class_count = self.class_counts[c]
                        num_unique_values = len(self.feature_values[i])
                        denominator = total_class_count + (self.k * num_unique_values)
                        prob = self.k / denominator
                    else:
                        # Get the pre-calculated probability
                        prob = self.conditional_probs[c][i][feature_value]
                    
                    # Add the log-probability
                    class_prob += math.log(prob)
                
                posteriors[c] = class_prob
            
            # Choose the class with the highest log probability
            best_class = max(posteriors, key=posteriors.get)
            predictions.append(best_class)
            
        return predictions

# --- Example Usage ---
if __name__ == "__main__":
    # The classic "Play Tennis" dataset
    # Features: [Outlook, Temperature, Humidity]
    X_train = [
        ['Sunny', 'Hot', 'High'],
        ['Sunny', 'Hot', 'High'],
        ['Overcast', 'Hot', 'High'],
        ['Rainy', 'Mild', 'High'],
        ['Rainy', 'Cool', 'Normal'],
        ['Rainy', 'Cool', 'Normal'],
        ['Overcast', 'Cool', 'Normal'],
        ['Sunny', 'Mild', 'High'],
        ['Sunny', 'Cool', 'Normal'],
        ['Rainy', 'Mild', 'Normal'],
        ['Sunny', 'Mild', 'Normal'],
        ['Overcast', 'Mild', 'High'],
        ['Overcast', 'Hot', 'Normal'],
        ['Rainy', 'Mild', 'High']
    ]
    # Labels: [Play?]
    y_train = [
        'No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No'
    ]

    # Create and train the model
    nb = CategoricalNaiveBayes(laplace_smoothing=1)
    nb.fit(X_train, y_train)

    # Create a new, unseen sample to predict
    # Sample 1: ['Sunny', 'Cool', 'High']
    # Sample 2: ['Rainy', 'Mild', 'Normal']
    X_test = [
        ['Sunny', 'Cool', 'High'],
        ['Rainy', 'Mild', 'Normal']
    ]

    predictions = nb.predict(X_test)
    
    print("--- Naive Bayes Classifier Results ---")
    print(f"\nTraining data: {len(X_train)} samples")
    print(f"Test data: {X_test}")
    print(f"\nPredictions: {predictions}")