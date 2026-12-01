import numpy as np

class node:
    def __init__(self,feature=None, threshold=None, left=None, right = None,*,value = None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
    def is_leaf_node(self):
        return self.value is not None


    
class decision_tree:
    def __init__(self, min_split=2, max_depth =10 , num_features = None):
        self.min_split = min_split
        self.max_depth = max_depth
        self.num_features = num_features
        self.root = None

    def fit(self,X,y):
        self.num_features = X.shape[1] if not  self.num_features else min(X.shape[1],self.num_features)
        self.root = self.creat_tree(X,y)

    def creat_tree(self,X,y,depth=0 ):
        n_sample , n_feature = X.shape
        num_labels= len(np.unique(y))

        # stopping criteria

        if(depth>= self.max_depth or num_labels == 1 or n_sample<self.min_split ):
            value = self._most_common_label(y) 
            return node(value=value)

        # best split
        feature_idxs = np.random.choice(n_feature,self.num_features,replace= False)

        best_threshold, best_featute = self.best_split(X,y,feature_idxs)

        left_idx,right_idx = self.split(X[:,best_featute],best_threshold)
        left = self.creat_tree(X[left_idx],y[left_idx],depth+1)
        right = self.creat_tree(X[right_idx],y[right_idx],depth+1)
        return node(best_featute,best_threshold,left,right)

    
    def best_split(self,X,y,feature_idxs):
        best_gain=-1
        split_idx,split_threshold= None,None
        for feature_idx in feature_idxs:
            X_column = X[:, feature_idx]
            thresholds = np.unique(X_column)
            for threshold in thresholds:
                gain = self.info_gain(y,X_column, threshold)
                if gain > best_gain:
                    best_gain = gain
                    split_idx = feature_idx
                    split_threshold = threshold

        return split_threshold , split_idx  

    def info_gain(self,y,X_column,threshold):
        parent_entropy = self.entropy(y)

        left_idx,right_idx = self.split(X_column,threshold)

        if len(left_idx)==0 or len(right_idx)==0:
            return 0 

        total_num = len(y)
        num_left ,num_right =len(left_idx),len(right_idx)
        entropy_l,entropy_r = self.entropy(y[left_idx]),self.entropy(y[right_idx])        

        child_entropy = (num_left/total_num)*entropy_l + (num_right/total_num)*entropy_r

        info_gain = parent_entropy - child_entropy
        return info_gain 
    
    def split(self,X_column,threshold):
        left_idx = np.argwhere(X_column <= threshold).flatten()
        right_idx = np.argwhere(X_column >  threshold).flatten()
        return left_idx , right_idx

    def entropy(self,y):
        histogram = np.bincount(y)
        ps =  histogram / len(y)
        return - np.sum([p * np.log(p) for p in ps if p>0])
    def _most_common_label(self, y):
        counts = {}
        for label in y:
            counts[label] = counts.get(label, 0) + 1
        return max(counts, key=counts.get)

    def predict(self,X):
        return np.array([self.traverse(x,self.root) for x in X])
    def traverse(self,X,Node):
        if Node.is_leaf_node():
            return Node.value
        if X[Node.feature]<= Node.threshold:
            return self.traverse(X, Node.left )
        return self.traverse(X, Node.right )


class random_forest:
    def __init__(self,min_split=2,num_trees=10,max_depth=10,num_feature=None):
        self.num_trees = num_trees
        self.min_split = min_split
        self.max_depth = max_depth
        self.num_feature = num_feature
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        for _ in range(self.num_trees):
            tree = decision_tree(max_depth=self.max_depth,min_split=self.min_split,num_features=self.num_trees)
            X_sample,y_sample = self.make_samples(X,y)
            tree.fit(X_sample,y_sample)
            self.trees.append(tree)

    def make_samples(self,X,y):
        n_samples = X.shape[0]
        idx = np.random.choice(n_samples,n_samples,replace=True)
        return X[idx],y[idx]

    def predict(self,X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        tree_preds = np.swapaxes(tree_preds,0,1)
        y_pred = np.array([self._most_common_label(tree_pred) for tree_pred in tree_preds])
        return y_pred

    def _most_common_label(self, y):
            counts = {}
            for label in y:
                counts[label] = counts.get(label, 0) + 1
            return max(counts, key=counts.get)