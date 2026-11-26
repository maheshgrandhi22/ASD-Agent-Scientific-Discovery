"""Docker-backed execution adapter with bounded output capture."""

import re
import subprocess
import time
import threading
import uuid


def _drain_output(stream, buffer, limit):
    """Drain a pipe fully while retaining no more than limit bytes."""
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break

            remaining = limit - len(buffer)
            if remaining > 0:
                buffer.extend(chunk[:remaining])
    finally:
        stream.close()


class DockerSandbox:
    """Execute Python in a disposable, constrained Docker container."""

    def __init__(self, image="python:3.12-slim"):
        if not isinstance(image, str) or not image.strip():
            raise ValueError("A Docker image name is required.")
        self.image = image

    def _run_docker_check(self, args):
        try:
            result = subprocess.run(
                ["docker", *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(
                "Docker is unavailable or did not respond."
            ) from error

        if result.returncode != 0:
            raise RuntimeError(
                (result.stderr or result.stdout or "Docker check failed").strip()
            )
        return result

    def execute(self, code, timeout_seconds=10):
        if not isinstance(code, str) or not code.strip():
            raise ValueError("Code must be a non-empty string.")

        if (
            not isinstance(timeout_seconds, int)
            or isinstance(timeout_seconds, bool)
            or not 1 <= timeout_seconds <= 60
        ):
            raise ValueError(
                "timeout_seconds must be an integer between 1 and 60."
            )

        try:
            self._run_docker_check(["info"])
            image_id = self._run_docker_check([
                "image", "inspect", "--format", "{{.Id}}", self.image
            ]).stdout.strip()
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
                raise RuntimeError("Docker returned an invalid image ID.")
        except RuntimeError as error:
            return {"status": "blocked", "output": "", "error": str(error)}

        container_name = f"asd-experiment-{uuid.uuid4().hex[:12]}"
        command = [
            "docker", "run",
            "--name", container_name,
            "--rm",
            "--interactive",
            "--pull", "never",
            "--network", "none",
            "--read-only",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--memory", "128m",
            "--memory-swap", "128m",
            "--log-driver", "none",
            "--cpus", "0.5",
            "--pids-limit", "64",
            "--user", "65534:65534",
            "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m",
            image_id,
            "python", "-I", "-S", "-",
        ]

        stdout_buffer = bytearray()
        stderr_buffer = bytearray()
        process = None
        readers = []
        writer = None
        input_errors = []
        deadline = time.monotonic() + timeout_seconds

        def write_input():
            try:
                with process.stdin:
                    process.stdin.write(code.encode("utf-8"))
            except BrokenPipeError:
                pass
            except (OSError, ValueError, UnicodeError) as error:
                input_errors.append(str(error))

        def cleanup():
            errors = []
            if process is not None:
                try:
                    if process.poll() is None:
                        process.kill()
                        process.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired) as error:
                    errors.append("Docker client cleanup: " + str(error))
            try:
                result = subprocess.run(
                    ["docker", "rm", "-f", container_name],
                    capture_output=True, text=True, timeout=5, check=False,
                )
                if result.returncode != 0 and "no such container" not in (
                    result.stderr or ""
                ).lower():
                    errors.append((result.stderr or "Removal failed").strip())
            except (OSError, subprocess.TimeoutExpired) as error:
                errors.append(str(error))
            return "; ".join(errors)

        def join_threads():
            for thread in ([writer] if writer else []) + readers:
                thread.join(timeout=1)
            return any(t.is_alive() for t in ([writer] if writer else []) + readers)

        try:
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            readers = [
                threading.Thread(target=_drain_output,
                    args=(process.stdout, stdout_buffer, 16000), daemon=True),
                threading.Thread(target=_drain_output,
                    args=(process.stderr, stderr_buffer, 4000), daemon=True),
            ]
            for reader in readers:
                reader.start()
            writer = threading.Thread(target=write_input, daemon=True)
            writer.start()
            process.wait(timeout=max(0, deadline - time.monotonic()))
            if join_threads():
                raise OSError("Docker I/O did not finish after process exit.")
            if input_errors:
                raise OSError("Docker input failed: " + input_errors[0])
        except subprocess.TimeoutExpired:
            warning = cleanup()
            join_threads()
            return {
                "status": "timeout",
                "output": stdout_buffer.decode("utf-8", errors="replace"),
                "error": f"Experiment exceeded {timeout_seconds} seconds."
                    + (" Cleanup unconfirmed: " + warning if warning else ""),
            }
        except (OSError, ValueError) as error:
            warning = cleanup() if process is not None else ""
            join_threads()
            return {
                "status": "blocked",
                "output": stdout_buffer.decode("utf-8", errors="replace"),
                "error": f"Docker execution failed: {error}"
                    + (" Cleanup unconfirmed: " + warning if warning else ""),
            }
        except BaseException:
            if process is not None:
                warning = cleanup()
                if warning:
                    print("Docker cleanup unconfirmed:", warning)
                join_threads()
            raise

        return_code = process.returncode
        return {
            "status": "success" if return_code == 0 else "error",
            "output": stdout_buffer.decode("utf-8", errors="replace"),
            "error": stderr_buffer.decode("utf-8", errors="replace"),
            "return_code": return_code,
        }
