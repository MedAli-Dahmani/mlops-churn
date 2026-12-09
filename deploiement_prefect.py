from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    clean_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    predict_flow,
    train_flow,
)

TIMEZONE = "Africa/Tunis"

if __name__ == "__main__":
    serve(
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedules=[Cron("0 2 * * *", timezone=TIMEZONE)],
        ),
        train_flow.to_deployment(
            name="ml-pipeline-train",
            schedules=[Cron("0 3 * * 1", timezone=TIMEZONE)],
        ),
        predict_flow.to_deployment(
            name="ml-pipeline-predict",
            schedules=[Cron("0 * * * *", timezone=TIMEZONE)],
        ),
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate", schedules=[]),
        install_flow.to_deployment(name="ml-pipeline-install", schedules=[]),
        clean_flow.to_deployment(name="ml-pipeline-clean", schedules=[]),
        code_flow.to_deployment(name="ml-pipeline-code", schedules=[]),
        limit=1,
    )
