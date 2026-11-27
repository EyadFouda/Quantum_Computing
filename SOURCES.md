# Sources and credit

1. Competition instructions: the team-supplied “Q Horizon 2026 - Problem Statement and Judging Rubric”, released 8 November 2026. The starter material itself was not attached. The submission URL is still marked “[to be added]” in this brief.
2. Aeberhard, S. & Forina, M. (1992). Wine [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PC7J and https://archive.ics.uci.edu/dataset/109/wine. CC BY 4.0. Chemical measurements from 178 wine samples, 13 attributes and three cultivars. This project uses the scikit-learn copy and labels 0/1/2, called A/B/C for presentation. It predicts cultivar, not quality, price or safety.
3. scikit-learn, load_wine documentation. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html
4. IBM Quantum Learning, Quantum kernel methods. https://quantum.cloud.ibm.com/learning/en/courses/quantum-machine-learning/quantum-kernel-methods. Background for encoding pairs of data points, calculating their overlap and using a precomputed kernel with a classical support-vector classifier.
5. IBM Quantum, Qiskit Statevector documentation. https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.quantum_info.Statevector and QuantumCircuit documentation: https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.QuantumCircuit
6. scikit-learn, Common pitfalls and recommended practices. https://scikit-learn.org/stable/common_pitfalls.html. Background for training-only transformations and avoiding test-data leakage.
7. scikit-learn, SVC documentation. https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html

Accessed 26 November 2026. URLs can describe newer library versions than the tested versions pinned in requirements.txt.

Code credit: the project-specific implementation and explanatory documents were generated with ChatGPT/Codex. The implementation uses Qiskit and scikit-learn library APIs; it does not copy a third-party notebook. The workflow follows IBM's documented quantum-kernel approach. The code for standard gates, classifiers, preprocessing, metrics and numerical operations comes from the credited packages. Do not describe the underlying method as a new invention.

AI disclosure: ChatGPT/Codex proposed the study, wrote and executed the Python experiment, checked circuit calculations, analysed the resulting outputs, and drafted the report, notebook, slides and team guide. All quoted experiment scores were measured by running that code in a Python 3.12 environment, not invented. Team members still need to review the work, run it themselves and record their actual individual contributions. The role allocation is a proposed review and presentation plan, not a claim of completed human work.
