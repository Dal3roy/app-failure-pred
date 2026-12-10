import random
from locust import HttpUser, task, between


class JobUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task(1)
    def health(self):
        self.client.get("/health")

    @task(5)
    def predict(self):
        self.client.post("/predict", json={
            "memory_GB": round(random.uniform(1, 64), 1),
            "network_log10_MBps": round(random.uniform(-1, 3), 2),
            "local_IO_log10_MBps": round(random.uniform(-2, 2), 2),
            "NFS_IO_log10_MBps": round(random.uniform(-3, 2), 2),
        })
