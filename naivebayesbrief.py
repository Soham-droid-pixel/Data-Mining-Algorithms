# --- 1. Import Section ---
import math  # What: Imports the built-in math library.
             # Why: We need it for `math.log()` to calculate log probabilities, 
             #      which prevents a "float underflow" error from 
             #      multiplying many small (0.x) probabilities together.

from collections import defaultdict 
             # What: Imports the 'defaultdict'.
             # Why: It's a dictionary that automatically creates a default 
             #      entry (like 0.0 or an empty dict) if you access a key 
             #      that doesn't exist. This simplifies our counting code.

# --- 2. Class Definition: CategoricalNaiveBayes ---
class CategoricalNaiveBayes:
    def __init__(self, laplace_smoothing=1):
        """
        Initialize the classifier.
        Args:
            laplace_smoothing (int): Also known as 'k'.
                                     What: A smoothing factor (usually 1).
                                     Why: To prevent zero-probability issues. If the
                                          word 'Sunny' never appeared with 'No' in
                                          training, P(Sunny|No) would be 0, making
                                          the whole prediction 0. Smoothing adds
                                          1 to all counts to prevent this.
        """
        self.k = laplace_smoothing
        
        # What: A dict to store class priors, e.g., P(Yes) = 0.64
        self.class_priors = defaultdict(float)
        
        # What: A nested dict to store conditional probabilities.
        #       e.g., self.conditional_probs['Yes'][0]['Sunny'] = 0.22
        #       (Probability of Feature 0 being 'Sunny' *given* the class is 'Yes')
        self.conditional_probs = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        
        # What: A set to store the unique class labels (e.g., {'Yes', 'No'}).
        self.classes = set()
        
        # What: A dict to store all unique values for each feature.
        #       e.g., {0: {'Sunny', 'Rainy', 'Overcast'}, 1: {'Hot', 'Mild', 'Cool'}}
        self.feature_values = defaultdict(set)
        
        # What: A dict to store the simple counts of each class (e.g., {'Yes': 9, 'No': 5}).
        self.class_counts = defaultdict(int)

    # --- 3. Fit (Training) Method ---
    def fit(self, X_train, y_train):
        """
        Train the Naive Bayes classifier.
        This method "learns" all the probabilities from the data.
        X_train (list of lists): Feature data
        y_train (list): Class labels
        """
        num_samples = len(y_train)
        num_features = len(X_train[0])
        
        # --- First Pass: Get all unique feature values ---
        # Why: We need to know all possible values (like 'Sunny', 'Hot') 
        #      for the Laplace smoothing denominator.
        for features in X_train:
            for i in range(num_features):
                self.feature_values[i].add(features[i])
        
        # --- Calculate Class Counts and Priors: P(Class) ---
        
        # What: Loops through all labels in the training data (e.g., 'No', 'No', 'Yes'...).
        for c in y_train:
            # What: Counts occurrences of each class.
            self.class_counts[c] += 1
            # What: Stores the unique class names.
            self.classes.add(c)
            
        # What: Loops through the final class counts (e.g., 'Yes': 9, 'No': 5).
        for c, count in self.class_counts.items():
            # What: Calculates the class prior probability.
            #       P(Class) = (Count of Class) / (Total Samples)
            self.class_priors[c] = count / num_samples
            
        # --- Calculate Conditional Probabilities: P(Feature | Class) ---
        
        # --- Step 1: Initialize all counts with smoothing factor 'k' ---
        # Why: This applies the '+k' (or '+1') part of the Laplace formula to the numerator.
        for c in self.classes:
            for i in range(num_features): # For each feature (e.g., Outlook)
                for v in self.feature_values[i]: # For each value (e.g., 'Sunny')
                    # What: Sets the *starting count* to `self.k` (e.g., 1).
                    self.conditional_probs[c][i][v] = self.k
        
        # --- Step 2: Add observed counts ---
        # What: Loops through the dataset again.
        for i in range(num_samples):
            features = X_train[i] # e.g., ['Sunny', 'Hot', 'High']
            c = y_train[i]        # e.g., 'No'
            
            # What: Loops through each feature in the sample (e.g., 'Sunny', then 'Hot'...).
            for feature_index, feature_value in enumerate(features):
                # What: Adds 1 to the count for this specific combination.
                #       e.g., conditional_probs['No'][0]['Sunny'] += 1
                self.conditional_probs[c][feature_index][feature_value] += 1
        
        # --- Step 3: Convert counts to probabilities (Divide by totals) ---
        # Why: Now we apply the denominator part of the Laplace formula.
        for c in self.classes: # e.g., 'Yes', then 'No'
            for i in range(num_features): # e.g., Outlook, then Temp...
                
                # What: Gets the total count for this class (e.g., 9 for 'Yes').
                total_class_count = self.class_counts[c]
                # What: Gets the number of unique values for this feature (e.g., 3 for Outlook).
                num_unique_values = len(self.feature_values[i])
                
                # What: This is the denominator for Laplace Smoothing.
                #       Denominator = (Total Count of Class) + (k * Number of Unique Values)
                #       e.g., for 'Yes' & Outlook: 9 + (1 * 3) = 12
                denominator = total_class_count + (self.k * num_unique_values)
                
                # What: Loops through all counts we stored (which are k + observed).
                for v, count in self.conditional_probs[c][i].items():
                    # What: Divides the final count by the denominator.
                    #       e.g., P(Sunny|Yes) = (Count(Sunny,Yes) + 1) / (Count(Yes) + 3)
                    self.conditional_probs[c][i][v] = count / denominator

    # --- 4. Predict Method ---
    def predict(self, X_test):
        """Predicts the class for a list of new samples."""
        
        # What: A list to store our final predictions.
        predictions = []
        
        # What: Loops through each new sample we want to classify.
        for features in X_test: # e.g., ['Sunny', 'Cool', 'High']
            
            # What: A dict to store the final "score" for each class.
            posteriors = {}
            
            # What: Loops through each possible class (e.g., 'Yes', then 'No').
            for c in self.classes:
                
                # --- Calculate the "score" for this class ---
                
                # What: Starts the score with the log of the class prior, P(Class).
                # Why: We use logs to turn multiplication into addition,
                #      preventing small numbers from becoming 0 (underflow).
                class_prob = math.log(self.class_priors[c])
                
                # What: Loops through each feature of the *test sample*.
                for i, feature_value in enumerate(features):
                    
                    # --- Handle unknown feature values ---
                    # What: Checks if this feature value (e.g., 'Cloudy') 
                    #       was ever seen during training.
                    if feature_value not in self.conditional_probs[c][i]:
                        # What: If not, we can't use the stored probability.
                        #       Instead, we just use the "pure" Laplace probability.
                        total_class_count = self.class_counts[c]
                        num_unique_values = len(self.feature_values[i])
                        denominator = total_class_count + (self.k * num_unique_values)
                        prob = self.k / denominator
                    else:
                        # What: If the value is known, get its pre-calculated prob.
                        #       e.g., P(Sunny|Yes)
                        prob = self.conditional_probs[c][i][feature_value]
                    
                    # What: Adds the log-probability of this feature to the total score.
                    #       log(A*B) = log(A) + log(B)
                    class_prob += math.log(prob)
                
                # What: Stores the final log-score for this class.
                posteriors[c] = class_prob
            
            # What: Finds the class name (key) that has the *highest* log-score.
            #       e.g., if posteriors = {'Yes': -5.2, 'No': -3.1}, this returns 'No'.
            best_class = max(posteriors, key=posteriors.get)
            
            # What: Adds the best class to our list of predictions.
            predictions.append(best_class)
            
        return predictions

# --- Example Usage ---
if __name__ == "__main__":
    # The classic "Play Tennis" dataset
    # Features: [Outlook, Temperature, Humidity]
    X_train = [
        ['Sunny', 'Hot', 'High'], ['Sunny', 'Hot', 'High'], ['Overcast', 'Hot', 'High'],
        ['Rainy', 'Mild', 'High'], ['Rainy', 'Cool', 'Normal'], ['Rainy', 'Cool', 'Normal'],
        ['Overcast', 'Cool', 'Normal'], ['Sunny', 'Mild', 'High'], ['Sunny', 'Cool', 'Normal'],
        ['Rainy', 'Mild', 'Normal'], ['Sunny', 'Mild', 'Normal'], ['Overcast', 'Mild', 'High'],
        ['Overcast', 'Hot', 'Normal'], ['Rainy', 'Mild', 'High']
    ]
    # Labels: [Play?]
    y_train = [
        'No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No'
    ]

    # --- 1. Create the model ---
    # What: Creates an "instance" of our classifier, with k=1.
    nb = CategoricalNaiveBayes(laplace_smoothing=1)
    
    # --- 2. Train the model ---
    # What: Calls the .fit() method to learn all the probabilities.
    nb.fit(X_train, y_train)

    # --- 3. Create test data ---
    X_test = [
        ['Sunny', 'Cool', 'High'],
        ['Rainy', 'Mild', 'Normal']
    ]

    # --- 4. Make predictions ---
    # What: Calls the .predict() method on the unseen test data.
    predictions = nb.predict(X_test)
    
    # What: Prints the results (emoji removed to prevent error).
    print("--- Naive Bayes Classifier Results ---")
    print(f"\nTraining data: {len(X_train)} samples")
    print(f"Test data: {X_test}")
    print(f"\nPredictions: {predictions}")