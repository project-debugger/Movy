// Movy for Unreal Engine 5 (see MovyComponent.h). Retargeting: Movy gives each joint's world rotation as the turn
// from its stand pose; at BeginPlay each bone's bind rotation is recorded with the turn that lays its bind direction
// onto the stand pose's (so the Mannequin's A-pose, a T-pose or any rest pose works); every tick
// bone rotation = MovyRotation * StandOffset * BindRotation, and the pelvis goes where Movy's hips are.
#include "MovyComponent.h"

#include "GameFramework/Actor.h"
#include "HAL/PlatformFileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

extern "C" {
#include "movy.h"
}

movy_db *UMovyComponent::Db = nullptr;
int UMovyComponent::DbUsers = 0;

UMovyComponent::UMovyComponent() {
  PrimaryComponentTick.bCanEverTick = true;
  PrimaryComponentTick.TickGroup = TG_PrePhysics;
  const TCHAR *M[][2] = {{TEXT("Hips"), TEXT("pelvis")}, {TEXT("Chest"), TEXT("spine_01")}, {TEXT("Chest2"), TEXT("spine_03")}, {TEXT("Chest3"), TEXT("spine_05")},
      {TEXT("Neck"), TEXT("neck_01")}, {TEXT("Head"), TEXT("head")}, {TEXT("LeftCollar"), TEXT("clavicle_l")}, {TEXT("LeftShoulder"), TEXT("upperarm_l")},
      {TEXT("LeftElbow"), TEXT("lowerarm_l")}, {TEXT("LeftWrist"), TEXT("hand_l")}, {TEXT("RightCollar"), TEXT("clavicle_r")}, {TEXT("RightShoulder"), TEXT("upperarm_r")},
      {TEXT("RightElbow"), TEXT("lowerarm_r")}, {TEXT("RightWrist"), TEXT("hand_r")}, {TEXT("LeftHip"), TEXT("thigh_l")}, {TEXT("LeftKnee"), TEXT("calf_l")},
      {TEXT("LeftAnkle"), TEXT("foot_l")}, {TEXT("LeftToe"), TEXT("ball_l")}, {TEXT("RightHip"), TEXT("thigh_r")}, {TEXT("RightKnee"), TEXT("calf_r")},
      {TEXT("RightAnkle"), TEXT("foot_r")}, {TEXT("RightToe"), TEXT("ball_r")}};
  for (auto &P : M) BoneMap.Add(P[0], FName(P[1]));
}

static FQuat MovyQuat(const float *Q) { return FQuat(Q[0], Q[1], Q[2], Q[3]); }

void UMovyComponent::BeginPlay() {
  Super::BeginPlay();
  if (!Db) {
    TArray<uint8> Bytes;
    const FString Path = FPaths::ProjectContentDir() / DatabasePath;
    if (!FFileHelper::LoadFileToArray(Bytes, *Path) || !(Db = movy_db_load_memory(Bytes.GetData(), Bytes.Num()))) {
      UE_LOG(LogTemp, Error, TEXT("Movy: cannot load %s: %s"), *Path, UTF8_TO_TCHAR(movy_last_error()));
      return;
    }
  }
  DbUsers++;
  Mesh = GetOwner()->FindComponentByClass<UPoseableMeshComponent>();
  if (!Mesh) { UE_LOG(LogTemp, Error, TEXT("Movy: the actor needs a PoseableMeshComponent")); return; }

  const FVector Loc = GetOwner()->GetActorLocation();
  Char = movy_char_new(Db, 0, 0, 0);
  movy_char_set_option(Char, MOVY_OPT_AXES, MOVY_AXES_UNREAL);
  movy_char_teleport(Char, Loc.X, Loc.Y, FMath::DegreesToRadians(GetOwner()->GetActorRotation().Yaw));
  SetStyle(Style);

  const int N = movy_joint_count(Db);
  const FQuat ActorInv = GetOwner()->GetActorQuat().Inverse();
  Bones.Init(NAME_None, N); BindRot.Init(FQuat::Identity, N); StandOffset.Init(FQuat::Identity, N);
  Pos.SetNum(N * 3); Rot.SetNum(N * 4);
  TArray<float> Stand; Stand.SetNum(N * 3); movy_stand_pose(Db, MOVY_AXES_UNREAL, Stand.GetData());
  auto S = [&](int J) { return FVector(Stand[J * 3], Stand[J * 3 + 1], Stand[J * 3 + 2]); };
  // the character's size: its pelvis height against Movy's
  if (const FName *Pelvis = BoneMap.Find(TEXT("Hips"))) {
    const float H = Mesh->GetBoneLocationByName(*Pelvis, EBoneSpaces::WorldSpace).Z - Mesh->GetComponentLocation().Z;
    if (H > 10) movy_char_set_option(Char, MOVY_OPT_SCALE, H / S(movy_joint_find(Db, "Hips")).Z);
  }
  for (int J = 0; J < N; J++) {
    const FName *B = BoneMap.Find(UTF8_TO_TCHAR(movy_joint_name(Db, J)));
    if (!B || Mesh->GetBoneIndex(*B) == INDEX_NONE) continue;
    // the bone's bind direction: toward the bone Movy's next joint maps to
    int C = -1; for (int K = 0; K < N; K++) if (movy_joint_parent(Db, K) == J && BoneMap.Find(UTF8_TO_TCHAR(movy_joint_name(Db, K)))) { C = K; break; }
    if (J == movy_joint_find(Db, "Hips")) C = movy_joint_find(Db, "Chest");
    if (C < 0) continue;
    // (in the actor's frame - X forward, as Movy's stand pose faces - whatever the mesh component's own rotation)
    const FName CB = BoneMap[UTF8_TO_TCHAR(movy_joint_name(Db, C))];
    const FVector BindDir = ActorInv.RotateVector(Mesh->GetBoneLocationByName(CB, EBoneSpaces::WorldSpace) - Mesh->GetBoneLocationByName(*B, EBoneSpaces::WorldSpace));
    Bones[J] = *B;
    BindRot[J] = ActorInv * Mesh->GetBoneRotationByName(*B, EBoneSpaces::WorldSpace).Quaternion();
    StandOffset[J] = FQuat::FindBetweenVectors(BindDir, S(C) - S(J));
  }
}

void UMovyComponent::TickComponent(float Dt, ELevelTick TickType, FActorComponentTickFunction *Fn) {
  Super::TickComponent(Dt, TickType, Fn);
  if (!Char || !Mesh) return;
  movy_input In = {};
  In.move[0] = MoveInput.X; In.move[1] = MoveInput.Y; In.face[0] = FaceInput.X; In.face[1] = FaceInput.Y;
  In.gait = (int)Gait; In.jump = bJump ? 1 : 0; bJump = false;
  movy_char_update(Char, &In, Dt);
  movy_char_positions(Char, Pos.GetData());
  movy_char_rotations(Char, Rot.GetData());

  // the actor follows the root on the ground; the bones are posed in world space
  float Root[3]; movy_char_root(Char, Root);
  AActor *A = GetOwner();
  A->SetActorLocation(FVector(Root[0], Root[1], A->GetActorLocation().Z));
  for (int J = 0; J < Bones.Num(); J++) {
    if (Bones[J] == NAME_None) continue;
    const FQuat Q = MovyQuat(&Rot[J * 4]) * StandOffset[J] * BindRot[J];
    Mesh->SetBoneRotationByName(Bones[J], Q.Rotator(), EBoneSpaces::WorldSpace);
  }
  // (Movy's floor is z = 0: the mesh component's origin is taken as the character's floor)
  const int H = movy_joint_find(Db, "Hips");
  if (Bones[H] != NAME_None) Mesh->SetBoneLocationByName(Bones[H], FVector(Pos[H * 3], Pos[H * 3 + 1], Pos[H * 3 + 2] + Mesh->GetComponentLocation().Z), EBoneSpaces::WorldSpace);
}

float UMovyComponent::GetSpeed() const { return Char ? movy_char_speed(Char) : 0.f; }

void UMovyComponent::SetStyle(const FString &Name) {
  Style = Name;
  if (!Char || !Db) return;
  if (Name.IsEmpty()) { movy_char_set_style(Char, 0); return; }
  int I = movy_style_find(Db, TCHAR_TO_UTF8(*Name));
  if (I < 0) {
    TArray<uint8> Bytes;
    const FString Path = FPaths::ProjectContentDir() / FPaths::GetPath(DatabasePath) / TEXT("styles") / (Name + TEXT(".gguf"));
    if (!FFileHelper::LoadFileToArray(Bytes, *Path) || (I = movy_db_add_style_memory(Db, Bytes.GetData(), Bytes.Num())) < 0) {
      UE_LOG(LogTemp, Error, TEXT("Movy: cannot load style %s: %s"), *Path, UTF8_TO_TCHAR(movy_last_error()));
      return;
    }
  }
  movy_char_set_style(Char, I);
}

void UMovyComponent::EndPlay(const EEndPlayReason::Type Reason) {
  if (Char) { movy_char_free(Char); Char = nullptr; }
  if (Db && --DbUsers == 0) { movy_db_free(Db); Db = nullptr; }
  Super::EndPlay(Reason);
}
