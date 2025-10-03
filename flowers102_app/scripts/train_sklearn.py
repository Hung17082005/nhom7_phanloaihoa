import os, argparse, numpy as np
from joblib import dump
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEI_DIR = os.path.join(APP_DIR, "weights")

def main(algo):
    X = np.load(os.path.join(WEI_DIR, "index_embeddings.npy"))
    y = np.load(os.path.join(WEI_DIR, "index_labels.npy"))

    if algo == "knn":
        clf = KNeighborsClassifier(n_neighbors=5, metric="cosine")
        out = "cls_knn.joblib"
    elif algo == "rf":
        clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
        out = "cls_rf.joblib"
    elif algo == "svm":
        clf = SVC(probability=True, kernel="rbf")
        out = "cls_svm.joblib"
    elif algo == "logreg":
        clf = LogisticRegression(max_iter=2000)
        out = "cls_logreg.joblib"
    elif algo == "dtree":
        clf = DecisionTreeClassifier(random_state=42)
        out = "cls_dtree.joblib"
    elif algo == "nb":
        clf = GaussianNB()
        out = "cls_nb.joblib"
    else:
        raise ValueError("algo must be one of knn, rf, svm, logreg, dtree, nb")

    clf.fit(X, y)
    dump(clf, os.path.join(WEI_DIR, out))
    print(f"✅ Saved {out} in {WEI_DIR}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["knn","rf","svm","logreg","dtree","nb"], required=True)
    args = ap.parse_args()
    main(args.algo)
