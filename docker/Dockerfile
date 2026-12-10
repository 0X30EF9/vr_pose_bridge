ARG BASE_IMAGE=ros:jazzy-ros-base
FROM ${BASE_IMAGE}

ARG USER_ID=1000
ARG GROUP_ID=1000
ARG USERNAME=rosuser
ARG INSTALL_SIM=0

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=jazzy \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    python3-dev \
    python3-pip \
    python3-venv \
    ros-jazzy-rmw-cyclonedds-cpp \
    sudo \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    existing_user="$(getent passwd "${USER_ID}" | cut -d: -f1 || true)"; \
    if [ -n "${existing_user}" ] && [ "${existing_user}" != "${USERNAME}" ]; then \
      userdel -r "${existing_user}" 2>/dev/null || userdel "${existing_user}"; \
    fi; \
    existing_group="$(getent group "${GROUP_ID}" | cut -d: -f1 || true)"; \
    if [ -n "${existing_group}" ] && [ "${existing_group}" != "${USERNAME}" ]; then \
      groupdel "${existing_group}" 2>/dev/null || true; \
    fi; \
    if ! getent group "${USERNAME}" >/dev/null 2>&1; then \
      groupadd --gid "${GROUP_ID}" "${USERNAME}"; \
    fi; \
    if ! id -u "${USERNAME}" >/dev/null 2>&1; then \
      useradd --uid "${USER_ID}" --gid "${GROUP_ID}" -m -s /bin/bash "${USERNAME}"; \
    fi; \
    usermod -aG dialout "${USERNAME}" || true; \
    echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/${USERNAME}"; \
    chmod 0440 "/etc/sudoers.d/${USERNAME}"

COPY requirements_simulation.txt /tmp/requirements_simulation.txt
RUN python3 -m venv --system-site-packages /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && if [ "${INSTALL_SIM}" = "1" ]; then \
         /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements_simulation.txt requests; \
       else \
         /opt/venv/bin/pip install --no-cache-dir numpy scipy requests roslibpy pin pytest; \
       fi \
    && rm -f /tmp/requirements_simulation.txt \
    && mkdir -p /workspaces/vr_pose_bridge \
    && chown -R "${USER_ID}:${GROUP_ID}" /opt/venv /workspaces

WORKDIR /workspaces/vr_pose_bridge

COPY docker/entrypoint.sh /ros_entrypoint_custom.sh
RUN sed -i 's/\r$//' /ros_entrypoint_custom.sh && chmod +x /ros_entrypoint_custom.sh

USER ${USERNAME}
ENTRYPOINT ["/ros_entrypoint_custom.sh"]
CMD ["/bin/bash"]
