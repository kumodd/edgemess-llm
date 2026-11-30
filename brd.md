
Business Requirements Document (BRD)

Project Name: EdgeMesh LLM – Distributed Multi-Device AI Application
Document Version: 1.0
Date: November 30, 2026
Target Platform: Android 11 and above

1. Executive Summary

1.1 Project Overview

EdgeMesh LLM is an Android application that enables users to run large language models locally by combining the computing resources of multiple smartphones.

Currently, running a large AI model requires a smartphone with substantial memory and processing capabilities. Many users cannot run these models because their devices do not have sufficient resources.

EdgeMesh LLM addresses this limitation by allowing two or three Android smartphones to work together as a single AI computing system.

One smartphone acts as the primary device, providing the user interface and managing the AI conversation. The remaining smartphones contribute their available memory and processing power to execute different parts of the AI model.

The devices communicate through a private wireless network without requiring an internet connection or external cloud services.

1.2 Problem Statement

Running large language models locally on smartphones presents several challenges:

Hardware Limitations: Large AI models require more memory and computing resources than many individual smartphones can provide.

Cloud Dependency: Users often depend on external AI services because their devices cannot run large models independently. This creates internet dependency and potential privacy concerns.

High Hardware Costs: Users may need to purchase expensive flagship smartphones to run advanced AI models locally.

Data Privacy: Sending prompts and personal information to external AI servers may not be acceptable for users handling sensitive information.

Limited Resource Utilization: Multiple smartphones owned by the same user cannot easily combine their available computing resources to run a single AI model.

1.3 Proposed Solution

EdgeMesh LLM will allow users to connect two or three Android smartphones and combine their computing capabilities to run a large language model locally.

For example:

A user has three Android smartphones.

Each smartphone has approximately 4 GB of available memory.

The application connects all three devices through a private Wi-Fi network.

The AI model is divided into smaller parts and distributed across the connected devices.

Each device processes its assigned portion of the model.

The primary device combines the results and displays the generated response.

This approach allows users to run models that would otherwise be difficult or impossible to run on a single device.

The initial target is a quantized language model with approximately 9 billion parameters.

2. Business Objectives and Success Criteria

The primary objective is to make local AI inference more accessible by combining the resources of multiple smartphones.

IDBusiness ObjectiveExpected OutcomeSuccess CriteriaO1Reduce Hardware RequirementsEnable large AI models to run across multiple smartphones instead of requiring one high-end device.Target approximately 9B parameter models using a three-device configuration, with per-device memory usage below 2.8 GB.O2Ensure Data PrivacyAllow users to interact with AI without sending their prompts or model data to external servers.No external data transmission during model installation, device pairing, or inference.O3Deliver Acceptable PerformanceProvide a usable AI conversation experience despite distributing computation across multiple devices.Target generation speed of 4–8 tokens per second, depending on device capabilities and network conditions.O4Simplify Device CollaborationAllow users without technical knowledge to connect devices and start using AI.Complete device pairing and model setup within 3 minutes under suitable network conditions.O5Support Different DevicesAllow smartphones with different hardware capabilities to contribute to AI processing.Automatically distribute workloads based on available device resources.O6Enable Offline AIAllow users to access AI functionality without internet connectivity.Core application functionality must remain available without an internet connection. 

3. Project Scope

3.1 In-Scope Features

The first release will include the following capabilities:

Connecting two or three Android smartphones to form a private AI computing cluster.

Designating one smartphone as the primary device and the remaining smartphones as supporting devices.

Discovering and pairing nearby devices securely.

Checking the available memory and computing capabilities of connected devices.

Automatically distributing the AI model across connected smartphones.

Transferring the required model files between devices.

Verifying model files to ensure successful and accurate installation.

Running AI models collaboratively across connected devices.

Providing a chat interface on the primary smartphone.

Displaying the connection and operational status of all devices.

Monitoring device battery levels, temperature, and performance.

Handling device disconnections and providing recovery options.

Operating without internet access or external cloud services.

3.2 Out-of-Scope Features

The following features are excluded from the initial release:

Connecting devices through the public internet.

Using cloud-based AI services as a backup.

Supporting iOS devices.

Supporting more than three smartphones.

Training or fine-tuning AI models across devices.

Synchronizing AI clusters across different geographical locations.

Supporting desktop computers or other operating systems.

4. User Roles

The application will support two types of devices.

4.1 Primary Device

The primary device is the main smartphone through which users interact with the application.

Its responsibilities include:

Providing the main application interface.

Creating and managing the device cluster.

Connecting supporting smartphones.

Checking the capabilities of connected devices.

Distributing the AI model across the cluster.

Managing AI conversations.

Coordinating AI processing across all connected devices.

Displaying generated responses.

Monitoring the overall health of the cluster.

4.2 Supporting Device

Supporting devices contribute their available computing resources to the AI processing workload.

Their responsibilities include:

Joining an existing device cluster.

Receiving their assigned portion of the AI model.

Processing assigned AI workloads.

Returning processing results to the primary device.

Maintaining their assigned model data during conversations.

Reporting battery, memory, temperature, and connection status.

Supporting devices should require minimal user interaction after successful pairing.

5. Functional Requirements

This section describes what the application must do from the user's and business's perspective.

IDFeatureBusiness RequirementPriorityFR-01Device Network SetupThe application must help users establish a private wireless connection between smartphones without requiring internet access.Must HaveFR-02Device DiscoveryThe primary device must be able to identify and display compatible smartphones available to join the cluster.Must HaveFR-03Secure Device PairingUsers must be able to securely connect supporting devices and prevent unauthorized devices from joining their cluster.Must HaveFR-04Device Capability AssessmentThe application must evaluate the available memory, processing capabilities, battery level, and operating temperature of each connected device.Must HaveFR-05Automatic Workload DistributionThe application must automatically determine how much AI processing each smartphone can handle based on its available resources.Must HaveFR-06Model DistributionThe application must divide and distribute the selected AI model across connected smartphones without requiring users to manage individual model components manually.Must HaveFR-07Model Installation VerificationThe application must verify that all required model files have been transferred successfully before allowing AI processing to begin.Must HaveFR-08Distributed AI ProcessingThe application must allow all connected smartphones to work together to generate AI responses.Must HaveFR-09AI Chat InterfaceUsers must be able to enter prompts and receive AI-generated responses through a single chat interface on the primary device.Must HaveFR-10Conversation ContinuityThe application must maintain conversation context across multiple interactions without unnecessarily repeating previous processing work.Must HaveFR-11Cluster MonitoringUsers must be able to view connected devices, their assigned workloads, and their operational status.Should HaveFR-12Performance MonitoringThe application should display AI response speed, processing delays, and overall cluster performance.Should HaveFR-13Battery and Temperature MonitoringThe application must monitor device health and warn users when a device has low battery or becomes too hot.Must HaveFR-14Device Disconnection HandlingIf a supporting device disconnects, the application must notify the user and provide options to recover the session.Should HaveFR-15Workload RedistributionWhere sufficient resources are available, the application should redistribute workloads when a supporting device becomes unavailable.Should HaveFR-16Offline OperationUsers must be able to install, configure, and operate the AI system without an internet connection, provided the required model files are available locally.Must Have 

6. Non-Functional Requirements

These requirements define the expected quality, reliability, security, and performance of the application.

6.1 Performance Requirements

The application should support approximately 9-billion-parameter quantized language models across two or three smartphones.

The target memory consumption should remain below 2.8 GB per device in the three-device configuration.

AI responses should be generated at a target speed of 4–8 tokens per second, depending on device hardware and network conditions.

Communication between connected devices should introduce minimal processing delays.

The application should prioritize faster and more capable devices when distributing workloads.

Performance should remain reasonably stable during continuous AI conversations.

6.2 Security and Privacy Requirements

User prompts and AI-generated responses must remain within the connected device cluster.

No user information, model data, or conversation history should be transmitted to external servers.

Communication between connected smartphones must be encrypted.

Only authorized devices should be allowed to join an active cluster.

The application must not expose its internal services to public networks.

The application must not collect external analytics or send telemetry data.

6.3 Reliability Requirements

The application should maintain stable communication between connected devices during AI processing.

Temporary network interruptions should not cause the entire application to crash.

The application should notify users when a device becomes unavailable.

The application should provide a way to resume or restart interrupted conversations.

Model files must be verified before they are used.

The application should handle unexpected application shutdowns gracefully.

6.4 Resource Management Requirements

The application must operate within the available memory of each smartphone.

It should distribute workloads according to the actual capabilities of connected devices.

It must monitor device temperature and reduce processing activity when necessary.

It should minimize unnecessary battery consumption.

Supporting devices should remain operational during active AI processing, subject to Android system restrictions.

6.5 Usability Requirements

Users should be able to create a cluster without technical knowledge.

Device discovery and pairing should require minimal manual configuration.

Model distribution should happen automatically.

Users should interact with AI through one central chat interface.

The application should clearly communicate errors, device status, and recovery instructions.

The application should provide clear feedback when model installation or cluster initialization is in progress.

6.6 Compatibility Requirements

The application must support Android 11 and above.

It should work across compatible Android smartphones with different hardware configurations.

Devices must support the required private wireless networking capabilities.

The application should support both 5 GHz and 6 GHz Wi-Fi where available.

7. User Journey and Expected Workflow

The following describes the expected user experience.

Step 1: Install the Application

The user installs EdgeMesh LLM on two or three compatible Android smartphones.

Step 2: Create a Cluster

The user opens the application on one smartphone and selects the option to create a new cluster.

This smartphone becomes the primary device.

Step 3: Connect Supporting Devices

The user opens the application on the remaining smartphones and selects the option to join an existing cluster.

The primary device discovers and securely connects to them.

Step 4: Assess Device Capabilities

The application automatically checks the available memory, processing power, battery levels, and temperature of each connected smartphone.

Step 5: Distribute the AI Model

The primary device determines how the AI model should be divided and distributes the required model files across the connected smartphones.

Users should not need to manually divide or configure the model.

Step 6: Initialize the AI System

Once all model components have been transferred and verified, the application prepares the cluster for AI processing.

The user receives a confirmation when the cluster is ready.

Step 7: Start an AI Conversation

The user enters a prompt on the primary smartphone.

The connected devices collaboratively process the request and return the generated response to the primary device.

The response appears in the central chat interface.

Step 8: Monitor the Cluster

The user can check the status of connected smartphones, their battery levels, temperature, and AI processing performance.

8. Business Constraints, Assumptions, and Risks

8.1 Assumptions

Users have access to at least two compatible Android smartphones.

All participating devices have sufficient available memory and storage.

Devices can establish a private wireless connection.

The required AI model is compatible with the application.

Users have the necessary permissions to allow background operation and device communication.

Devices remain within a reasonable wireless communication range.

8.2 Risks and Mitigation Strategies

RiskPotential Business ImpactProposed MitigationUnstable Wi-Fi ConnectionSlow responses or interrupted AI conversations.Prefer 5 GHz or 6 GHz Wi-Fi and provide network quality warnings.Different Device CapabilitiesOne slower smartphone may reduce the overall system performance.Automatically assign workloads based on device capabilities.High Battery ConsumptionUsers may experience rapid battery drain during extended AI sessions.Monitor battery levels and provide power consumption warnings.Device OverheatingContinuous AI processing may reduce performance or affect device usability.Monitor temperature and automatically reduce processing when necessary.Android Background RestrictionsSupporting devices may stop processing when applications are running in the background.Keep active processing services running with appropriate Android permissions and notifications.Insufficient MemoryA device may not have enough resources to handle its assigned workload.Evaluate available resources before distributing the AI model.Device DisconnectionAn interrupted connection may stop AI response generation.Notify users and provide recovery or workload redistribution options.Model Transfer FailureIncomplete model files may prevent the cluster from starting.Verify transferred files and retry unsuccessful transfers. 

9. Delivery Milestones

The project will be delivered in three phases.

Phase 1: Basic Application and Two-Device Prototype

Timeline: Weeks 1–3

Expected deliverables:

Basic Android application.

Primary and supporting device roles.

Private wireless device connectivity.

Basic device pairing.

Support for distributing an AI model across two smartphones.

Initial collaborative AI inference.

Basic chat interface.

Phase Completion Criteria: Two Android smartphones can successfully collaborate to run an AI model and generate responses.

Phase 2: Three-Device Support and Automated Model Distribution

Timeline: Weeks 4–6

Expected deliverables:

Support for three connected smartphones.

Automatic assessment of device capabilities.

Automatic AI model distribution.

Model transfer and installation verification.

Improved processing coordination.

Conversation continuity across multiple prompts.

Phase Completion Criteria: Three Android smartphones can collaboratively run the target 9B parameter model with automatic workload distribution.

Phase 3: Security, Reliability, and User Experience

Timeline: Weeks 7–8

Expected deliverables:

Secure device communication.

Improved device pairing.

Battery and temperature monitoring.

Device disconnection handling.

Workload redistribution and recovery options.

Cluster monitoring dashboard.

Performance optimization.

Final user experience improvements.

Phase Completion Criteria: The application provides a stable, secure, and usable distributed AI experience across two or three Android smartphones.

10. Project Success Criteria

The project will be considered successful when the following conditions are met:

Users can connect two or three Android smartphones to create a private AI computing cluster.

The application can automatically assess device capabilities and distribute workloads.

A target 9B parameter quantized language model can run collaboratively across three smartphones.

Users can interact with the distributed model through a single chat interface.

AI conversations work without internet connectivity.

User prompts, model data, and responses remain within the private device cluster.

The system achieves a target generation speed of 4–8 tokens per second under suitable hardware and network conditions.

The application handles device disconnections, battery limitations, and overheating gracefully.

Non-technical users can complete the initial cluster setup within three minutes under suitable conditions.

11. Expected Business Outcome

EdgeMesh LLM aims to make advanced local AI more accessible by allowing multiple smartphones to function as a shared computing platform.

Instead of requiring users to purchase a single expensive smartphone capable of running a large language model, the application enables them to combine the resources of devices they already own.

The expected outcome is an affordable, privacy-focused, offline AI platform that reduces dependence on cloud-based AI services and makes larger language models accessible on a wider range of Android devices.

