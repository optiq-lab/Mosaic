#include <thread>
#include <mutex>
#include <condition_variable>
#include <future>
#include <vector>
#include <cuda_runtime.h>

class WorkerThread {
public:
    WorkerThread(size_t queueCapacity = 1024, int cudaDeviceId = -1)
        : stopFlag(false), queueCapacity(queueCapacity), head(0), tail(0), cudaDeviceId(cudaDeviceId) {
        tasks.resize(queueCapacity);

        worker = std::thread([this]() {
            threadLoop();
        });
    }

    ~WorkerThread() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stopFlag = true;
        }
        cv.notify_all();
        worker.join();
    }

    template<typename F>
    std::future<void> postTask(F&& func) {
        std::packaged_task<void()> task(std::forward<F>(func));
        std::future<void> future = task.get_future();
        {
            std::unique_lock<std::mutex> lock(mtx);
            cv.wait(lock, [this]() { return (tail + 1) % queueCapacity != head; }); // wait for queue space

            tasks[tail] = std::move(task);
            tail = (tail + 1) % queueCapacity;
        }
        cv.notify_one();
        return future;
    }

private:
    void threadLoop() {
        // cudaSetDevice is thread-local: each worker pins its own CUDA device
        // without affecting the main thread or other workers.
        if (cudaDeviceId >= 0) cudaSetDevice(cudaDeviceId);

        while (true) {
            std::packaged_task<void()> task;
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv.wait(lock, [this]() { return head != tail || stopFlag; });
                if (stopFlag && head == tail) break;

                task = std::move(tasks[head]);
                head = (head + 1) % queueCapacity;
            }
            task();
        }
    }

    std::thread worker;

    std::vector<std::packaged_task<void()>> tasks;
    size_t queueCapacity;
    size_t head;
    size_t tail;

    std::mutex mtx;
    std::condition_variable cv;
    bool stopFlag;
    int cudaDeviceId;
};
