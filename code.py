import pandas as pd
import numpy as np
import matplotlib.pyplot as plt         

# loading data..................
test_data = pd.read_excel("CarData/testdata.xlsx")
order = {
    1:   ["low", "med", "high", "vhigh"],
    2:    ["low", "med", "high", "vhigh"],
    3:    [2, 3, 4, "5more"],
    4:  [2, 4, "more"],
    5: ["small", "med", "big"],
    6:   ["low", "med", "high"],
}
for c, cats in order.items():
    test_data[c] = test_data[c].map({v: i for i, v in enumerate(cats)})
label_order = ["unacc", "acc", "good", "vgood"]
label_map = {v: i for i, v in enumerate(label_order)}
test_data[7] = test_data[7].map(label_map)
X_test = np.array(test_data[[1,2,3,4,5,6]])

y_test = np.array(test_data[[7]]).reshape(-1,) 
train_data = pd.read_excel("CarData/traindata.xlsx")
order = {
    1:   ["low", "med", "high", "vhigh"],
    2:    ["low", "med", "high", "vhigh"],
    3:    [2, 3, 4, "5more"],
    4:  [2, 4, "more"],
    5:    ["small", "med", "big"],
    6:   ["low", "med", "high"],
}
for c, cats in order.items():
    train_data[c] = train_data[c].map({v: i for i, v in enumerate(cats)})
label_order = ["unacc", "acc", "good", "vgood"]
label_map = {v: i for i, v in enumerate(label_order)}
train_data[7] = train_data[7].map(label_map)
X_train = np.array(train_data[[1,2,3,4,5,6]]) 
y_train = np.array(train_data[[7]]).reshape(-1,)

# model .................
from tree import decision_tree, random_forest
########## GRAPHS ##########
############  Number of trees vs accuracy ##################


# n_list = [6, 10 , 15 , 20, 25 , 30 , 35 , 40 ]
# n_runs = 5

# means = []
# for n in n_list:
#     scores = []
#     for run in range(n_runs):
#         model = random_forest(num_trees=n, max_depth=30, min_split=3)
#         model.fit(X_train, y_train)
#         pred = model.predict(X_test)
#         scores.append(np.mean(pred == y_test))
#     means.append(np.mean(scores))
#     print(n, means[-1])      

# plt.plot(n_list, means, marker="o", label="random forest")

# model = decision_tree(min_split=2, max_depth=30)
# model.fit(X_train, y_train)
# pred = model.predict(X_test)
# single_tree_acc = np.sum(pred == y_test) / len(y_test)

# plt.axhline(single_tree_acc, color="gray", linestyle="--", label="single tree")
# plt.xlabel("number of trees")
# plt.ylabel("test accuracy")
# plt.ylim(0.965, 0.99)
# plt.legend()
# plt.title("Number of trees vs Accuracy")
# plt.show()

####### Number of splits ############

# n_list = [2, 3, 4]
# n_runs = 5

# means = []
# for n in n_list:
#     scores = []
#     for run in range(n_runs):
#         model = random_forest(num_trees=40, max_depth=10, min_split=n)
#         model.fit(X_train, y_train)
#         pred = model.predict(X_test)
#         scores.append(np.mean(pred == y_test))
#     means.append(np.mean(scores))
#     print(n, means[-1]) 
# plt.plot(n_list, means, marker="o", label="random forest")
# tree_scores = []
# for n in n_list:
#     model = decision_tree(max_depth=10, min_split=n)
#     model.fit(X_train, y_train)
#     pred = model.predict(X_test)
#     tree_scores.append(np.mean(pred == y_test))
#     print(n, tree_scores[-1])
# plt.plot(n_list, tree_scores, marker="o", label="decision tree")
# plt.xlabel("number of splits")
# plt.ylabel("test accuracy")
# plt.ylim(0.95, 0.98)
# plt.legend()
# plt.title("Number of splits VS Accuracy")
# plt.show()

############# Max Depth vs Accuracy #################

# n_list = [2,3,4,5,6,7,8,9,10,11,12]
# n_runs = 5

# means = []
# for n in n_list:
#     scores = []
#     for run in range(n_runs):
#         model = random_forest(num_trees=35, max_depth=n, min_split=2)
#         model.fit(X_train, y_train)
#         pred = model.predict(X_test)
#         scores.append(np.mean(pred == y_test))
#     means.append(np.mean(scores))
#     print(n, means[-1]) 
# plt.plot(n_list, means, marker="o", label="random forest")
# tree_scores = []
# for n in n_list:
#     model = decision_tree(max_depth=n, min_split=2)
#     model.fit(X_train, y_train)
#     pred = model.predict(X_test)
#     tree_scores.append(np.mean(pred == y_test))
#     print(n, tree_scores[-1])
# plt.plot(n_list, tree_scores, marker="o", label="decision tree")

# plt.xlabel("max depth")
# plt.ylabel("test accuracy")
# plt.ylim(0.75, 0.99)
# plt.legend()
# plt.title("Max Depth VS Accuracy")
# plt.show()
####################

model = decision_tree(min_split=3, max_depth=11)
model.fit(X_train, y_train)
pred = model.predict(X_test)

accuracy = np.sum(pred == y_test) / len(y_test)
print(f"Accuracy: {accuracy * 100:.2f}%")

model = random_forest( num_trees=40 , max_depth=11 , min_split=3)
model.fit(X_train, y_train)
pred = model.predict(X_test)

accuracy = np.sum(pred == y_test) / len(y_test)
print(f"Accuracy: {accuracy * 100:.2f}%")