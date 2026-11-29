// Movy for Unreal Engine 5: drives a UPoseableMeshComponent (any humanoid skeleton) with Movy's locomotion.
//
// Setup: copy runtime/c/movy.c, runtime/c/movy.h and these two files into Source/<YourGame>/Movy/; put
// Movy-Moves.gguf in Content/Movy/ (add "+DirectoriesToAlwaysStageAsNonUFS=(Path="Movy")" to DefaultGame.ini so it
// ships). On your character: add a PoseableMesh component with your skeletal mesh, add this component, set its bone
// names if they are not the UE5 Mannequin's, and every frame set MoveInput / Gait (from your input or AI).
// Unreal axes (X forward, Y right, Z up, cm) are handled by the core (MOVY_AXES_UNREAL).
#pragma once

#include "Components/ActorComponent.h"
#include "Components/PoseableMeshComponent.h"
#include "CoreMinimal.h"
#include "MovyComponent.generated.h"

struct movy_db;
struct movy_char;

UENUM(BlueprintType)
enum class EMovyGait : uint8 { Walk = 0, Jog = 1, Run = 2, Sprint = 3, Crouch = 4 };

UCLASS(ClassGroup = (Animation), meta = (BlueprintSpawnableComponent))
class UMovyComponent : public UActorComponent {
  GENERATED_BODY()
 public:
  UMovyComponent();

  /** wanted travel on the ground (world X, Y), length 0..1 */
  UPROPERTY(BlueprintReadWrite, Category = "Movy") FVector2D MoveInput = FVector2D::ZeroVector;
  /** direction to keep facing while moving (strafe / aim); zero = face where you go */
  UPROPERTY(BlueprintReadWrite, Category = "Movy") FVector2D FaceInput = FVector2D::ZeroVector;
  UPROPERTY(BlueprintReadWrite, EditAnywhere, Category = "Movy") EMovyGait Gait = EMovyGait::Walk;
  UFUNCTION(BlueprintCallable, Category = "Movy") void Jump() { bJump = true; }
  UFUNCTION(BlueprintCallable, Category = "Movy") float GetSpeed() const;

  /** Movy joint -> your skeleton's bone (defaults: UE5 Mannequin) */
  UPROPERTY(EditAnywhere, Category = "Movy") TMap<FString, FName> BoneMap;
  UPROPERTY(EditAnywhere, Category = "Movy") FString DatabasePath = TEXT("Movy/Movy-Moves.gguf"); // under Content/
  /** movement style: one of 100STYLE's 100 (Zombie, Old, Proud, ...) from Content/Movy/styles/; empty: the base motion */
  UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Movy") FString Style;
  UFUNCTION(BlueprintCallable, Category = "Movy") void SetStyle(const FString &Name);

 protected:
  virtual void BeginPlay() override;
  virtual void EndPlay(const EEndPlayReason::Type Reason) override;
  virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction *ThisTickFunction) override;

 private:
  static movy_db *Db;
  static int DbUsers;
  movy_char *Char = nullptr;
  UPoseableMeshComponent *Mesh = nullptr;
  bool bJump = false;
  TArray<FName> Bones;          // per Movy joint (NAME_None: unmapped)
  TArray<FQuat> BindRot;        // component-space bind rotation of each bone
  TArray<FQuat> StandOffset;    // bind direction -> Movy stand-pose direction
  TArray<float> Pos, Rot;
};
