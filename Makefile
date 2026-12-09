.RECIPEPREFIX := >
.PHONY: mlflow mlflow-stop

mlflow:
> @if [ -s .mlflow.pid ] && ps -p "$$(cat .mlflow.pid)" -o args= | grep -Fxq './venv/bin/python pipeline_prefect.py --flow mlflow'; then \
>     echo "MLflow est déjà lancé par make."; exit 0; \
> fi; \
> setsid ./venv/bin/python pipeline_prefect.py --flow mlflow \
>     </dev/null >mlflow.log 2>&1 & \
> echo $$! > .mlflow.pid; \
> echo "Démarrage de MLflow. Journal : mlflow.log"

mlflow-stop:
> @if [ ! -s .mlflow.pid ]; then echo "Aucun lancement enregistré."; exit 0; fi; \
> pid=$$(cat .mlflow.pid); \
> if ps -p "$$pid" -o args= | grep -Fxq './venv/bin/python pipeline_prefect.py --flow mlflow'; then \
>     /bin/kill -TERM -- "-$$pid" || exit 1; \
> fi; \
> rm -f .mlflow.pid; \
> echo "MLflow arrêté."
